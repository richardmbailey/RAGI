"""Persistent authenticated inventory trees for incremental knowledge-body roots."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from super_rag.retrieval.contracts import canonical_digest, canonical_json_bytes

MERKLE_INVENTORY_SCHEME = "ragi-merkle-treap-inventory.v1"
EMPTY_MERKLE_ROOT = canonical_digest(
    {"schema_version": MERKLE_INVENTORY_SCHEME, "empty": True}
)
_STRUCTURAL_DIFF_LOAD_BUDGET = 1_000


class _StructuralDiffTooWideError(RuntimeError):
    """Internal signal to use the bounded-memory SQLite comparison."""


class MerkleInventoryNodeMissingError(ValueError):
    """A referenced immutable inventory node is not present locally."""


@dataclass(frozen=True)
class InventoryRecord:
    relative_path: str
    component: str
    payload: Mapping[str, object]
    encoded_payload: bytes | None = None


@dataclass(frozen=True)
class _Node:
    digest: str
    relative_path: str
    priority: str
    payload: Mapping[str, object]
    left_digest: str
    right_digest: str


class MerkleInventoryStore:
    """Store immutable deterministic-treap nodes in SQLite.

    The component root authenticates every path and file record below it. Updating,
    replacing, or removing one path writes only the search path from that leaf to
    the root. Old nodes remain valid, so a crash before pointer publication cannot
    destroy the predecessor inventory.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.path.is_symlink():
            raise ValueError("Merkle inventory database cannot be a symbolic link")
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS inventory_nodes (
                    node_digest TEXT PRIMARY KEY,
                    relative_path TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    payload_json BLOB NOT NULL,
                    left_digest TEXT NOT NULL,
                    right_digest TEXT NOT NULL
                ) WITHOUT ROWID
                """
            )

    def build_roots(
        self,
        records: Iterable[InventoryRecord],
        *,
        components: Iterable[str],
    ) -> dict[str, str]:
        """Build canonical roots in linear time from one complete trusted inventory."""

        grouped: dict[str, list[InventoryRecord]] = {
            component: [] for component in components
        }
        for record in records:
            grouped.setdefault(record.component, []).append(record)
        roots: dict[str, str] = {}
        self.initialize()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            for component, items in grouped.items():
                ordered = sorted(items, key=lambda item: item.relative_path)
                if len({item.relative_path for item in ordered}) != len(ordered):
                    raise ValueError("Merkle inventory paths must be unique")
                roots[component] = self._build_component(connection, ordered)
            connection.commit()
        return roots

    def build_roots_streaming(
        self,
        records: Iterable[InventoryRecord],
        *,
        components: Iterable[str],
        batch_size: int = 1_000,
    ) -> dict[str, str]:
        """Build roots through SQLite without retaining the inventory in memory.

        This is intended for one-time migration of a large authenticated legacy
        inventory. The temporary table supplies both external sorting and durable
        child-digest lookups while the immutable successor nodes are constructed.
        """

        if batch_size < 1:
            raise ValueError("Merkle inventory batch size must be positive")
        requested_components = tuple(dict.fromkeys(components))
        self.initialize()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                CREATE TEMP TABLE inventory_build_staging (
                    row_id INTEGER PRIMARY KEY,
                    component TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    payload_json BLOB NOT NULL,
                    left_id INTEGER,
                    right_id INTEGER,
                    node_digest TEXT,
                    UNIQUE (component, relative_path)
                )
                """
            )
            batch: list[tuple[str, str, str, bytes]] = []
            try:
                for record in records:
                    batch.append(
                        (
                            record.component,
                            record.relative_path,
                            _priority(record.relative_path),
                            _encoded_record_payload(record),
                        )
                    )
                    if len(batch) >= batch_size:
                        self._stage_records(connection, batch)
                        batch.clear()
                if batch:
                    self._stage_records(connection, batch)
            except sqlite3.IntegrityError as error:
                raise ValueError("Merkle inventory paths must be unique") from error

            discovered = tuple(
                str(row[0])
                for row in connection.execute(
                    "SELECT DISTINCT component FROM inventory_build_staging ORDER BY component"
                )
            )
            component_names = tuple(
                dict.fromkeys((*requested_components, *discovered))
            )
            roots = {
                component: self._build_staged_component(connection, component)
                for component in component_names
            }
            connection.execute("DROP TABLE inventory_build_staging")
            connection.commit()
        return roots

    @staticmethod
    def _stage_records(
        connection: sqlite3.Connection,
        rows: list[tuple[str, str, str, bytes]],
    ) -> None:
        connection.executemany(
            """
            INSERT INTO inventory_build_staging (
                component, relative_path, priority, payload_json
            ) VALUES (?, ?, ?, ?)
            """,
            rows,
        )

    def _build_staged_component(
        self,
        connection: sqlite3.Connection,
        component: str,
    ) -> str:
        stack: list[tuple[int, str]] = []
        for row_id, priority in connection.execute(
            """
            SELECT row_id, priority
            FROM inventory_build_staging
            WHERE component = ?
            ORDER BY relative_path
            """,
            (component,),
        ):
            current_id = int(row_id)
            current_priority = str(priority)
            previous_id: int | None = None
            while stack and stack[-1][1] > current_priority:
                previous_id = stack.pop()[0]
            if stack:
                connection.execute(
                    "UPDATE inventory_build_staging SET right_id = ? WHERE row_id = ?",
                    (current_id, stack[-1][0]),
                )
            if previous_id is not None:
                connection.execute(
                    "UPDATE inventory_build_staging SET left_id = ? WHERE row_id = ?",
                    (previous_id, current_id),
                )
            stack.append((current_id, current_priority))
        if not stack:
            return EMPTY_MERKLE_ROOT
        root_id = stack[0][0]

        rows = connection.execute(
            """
            SELECT row_id, relative_path, priority, payload_json, left_id, right_id
            FROM inventory_build_staging
            WHERE component = ?
            ORDER BY priority DESC, relative_path DESC
            """,
            (component,),
        )
        for row_id, relative_path, priority, payload_json, left_id, right_id in rows:
            left_digest = self._staged_digest(connection, left_id)
            right_digest = self._staged_digest(connection, right_id)
            payload = json.loads(bytes(payload_json))
            if not isinstance(payload, dict):
                raise ValueError("Merkle inventory node payload is malformed")
            digest = _node_digest(
                str(relative_path),
                str(priority),
                payload,
                left_digest,
                right_digest,
            )
            connection.execute(
                "UPDATE inventory_build_staging SET node_digest = ? WHERE row_id = ?",
                (digest, int(row_id)),
            )
            connection.execute(
                """
                INSERT OR IGNORE INTO inventory_nodes (
                    node_digest, relative_path, priority, payload_json,
                    left_digest, right_digest
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    digest,
                    str(relative_path),
                    str(priority),
                    bytes(payload_json),
                    left_digest,
                    right_digest,
                ),
            )
        root_digest = self._staged_digest(connection, root_id)
        if root_digest == EMPTY_MERKLE_ROOT:
            raise ValueError("Merkle inventory root was not constructed")
        return root_digest

    @staticmethod
    def _staged_digest(
        connection: sqlite3.Connection,
        row_id: int | None,
    ) -> str:
        if row_id is None:
            return EMPTY_MERKLE_ROOT
        row = connection.execute(
            "SELECT node_digest FROM inventory_build_staging WHERE row_id = ?",
            (row_id,),
        ).fetchone()
        if row is None or row[0] is None:
            raise ValueError("Merkle inventory child digest is unavailable")
        return str(row[0])

    def apply(
        self,
        roots: Mapping[str, str],
        *,
        upserts: Iterable[InventoryRecord] = (),
        removals: Iterable[tuple[str, str]] = (),
        remove_prefixes: Iterable[tuple[str, str]] = (),
    ) -> dict[str, str]:
        """Return successor roots after applying only the supplied authenticated delta."""

        successor = dict(roots)
        self.initialize()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            for component, relative_path in removals:
                root = successor.get(component, EMPTY_MERKLE_ROOT)
                successor[component] = self._delete(connection, root, relative_path)
            for component, prefix in remove_prefixes:
                root = successor.get(component, EMPTY_MERKLE_ROOT)
                successor[component] = self._delete_prefix(connection, root, prefix)
            for record in upserts:
                root = successor.get(record.component, EMPTY_MERKLE_ROOT)
                successor[record.component] = self._insert(connection, root, record)
            connection.commit()
        return successor

    def find(
        self,
        root_digest: str,
        relative_path: str,
    ) -> InventoryRecord | None:
        """Read and authenticate one record through its deterministic search path."""

        self.initialize()
        with self._connect() as connection:
            current = root_digest
            lower: str | None = None
            upper: str | None = None
            while current != EMPTY_MERKLE_ROOT:
                node = self._load_node(connection, current)
                if lower is not None and node.relative_path <= lower:
                    raise ValueError("Merkle inventory violates its lower path bound")
                if upper is not None and node.relative_path >= upper:
                    raise ValueError("Merkle inventory violates its upper path bound")
                if relative_path == node.relative_path:
                    component = str(node.payload.get("component", ""))
                    file_payload = node.payload.get("file")
                    if not component or not isinstance(file_payload, dict):
                        raise ValueError("Merkle inventory node payload is malformed")
                    return InventoryRecord(relative_path, component, file_payload)
                if relative_path < node.relative_path:
                    upper = node.relative_path
                    current = node.left_digest
                else:
                    lower = node.relative_path
                    current = node.right_digest
        return None

    def iter_records(self, root_digest: str) -> Iterable[InventoryRecord]:
        """Yield one authenticated component inventory in canonical path order.

        Only the search stack is retained in memory. Each immutable node is
        authenticated as it is reached, so callers can compare large inventories
        without constructing a second complete Python object graph.
        """

        self.initialize()

        def records() -> Iterable[InventoryRecord]:
            with self._connect() as connection:
                stack: list[_Node] = []
                current = root_digest
                previous_path: str | None = None
                while current != EMPTY_MERKLE_ROOT or stack:
                    while current != EMPTY_MERKLE_ROOT:
                        node = self._load_node(connection, current)
                        stack.append(node)
                        current = node.left_digest
                    node = stack.pop()
                    if previous_path is not None and node.relative_path <= previous_path:
                        raise ValueError("Merkle inventory paths are not unique and sorted")
                    component = str(node.payload.get("component", ""))
                    file_payload = node.payload.get("file")
                    if not component or not isinstance(file_payload, dict):
                        raise ValueError("Merkle inventory node payload is malformed")
                    previous_path = node.relative_path
                    yield InventoryRecord(
                        relative_path=node.relative_path,
                        component=component,
                        payload=file_payload,
                    )
                    current = node.right_digest

        return iter(records())

    def iter_differences(
        self,
        base_root_digest: str,
        current_root_digest: str,
    ) -> Iterable[tuple[InventoryRecord | None, InventoryRecord | None]]:
        """Yield record changes while skipping identical authenticated subtrees.

        The inventory is a deterministic treap: a given set of path records has
        one canonical tree shape. Persistent updates therefore retain the digest
        of every untouched subtree. The comparison below splits only the changed
        search paths and stops immediately whenever the two subtree digests are
        equal. Small updates consequently cost roughly the changed records times
        the tree depth instead of a Python walk over the complete inventory.
        """

        self.initialize()

        def differences() -> Iterable[
            tuple[InventoryRecord | None, InventoryRecord | None]
        ]:
            with self._connect() as connection:
                virtual_nodes: dict[str, _Node] = {}
                loaded_nodes = 0

                def resolve(digest: str) -> _Node:
                    nonlocal loaded_nodes
                    virtual = virtual_nodes.get(digest)
                    if virtual is not None:
                        return virtual
                    loaded_nodes += 1
                    if loaded_nodes > _STRUCTURAL_DIFF_LOAD_BUDGET:
                        raise _StructuralDiffTooWideError
                    return self._load_node(connection, digest)

                def record(node: _Node) -> InventoryRecord:
                    component = str(node.payload.get("component", ""))
                    file_payload = node.payload.get("file")
                    if not component or not isinstance(file_payload, dict):
                        raise ValueError("Merkle inventory node payload is malformed")
                    return InventoryRecord(node.relative_path, component, file_payload)

                def compose(node: _Node, left_digest: str, right_digest: str) -> str:
                    if (
                        left_digest == node.left_digest
                        and right_digest == node.right_digest
                    ):
                        return node.digest
                    digest = _node_digest(
                        node.relative_path,
                        node.priority,
                        node.payload,
                        left_digest,
                        right_digest,
                    )
                    virtual_nodes[digest] = _Node(
                        digest=digest,
                        relative_path=node.relative_path,
                        priority=node.priority,
                        payload=node.payload,
                        left_digest=left_digest,
                        right_digest=right_digest,
                    )
                    return digest

                def split(
                    root_digest: str,
                    relative_path: str,
                ) -> tuple[str, InventoryRecord | None, str]:
                    if root_digest == EMPTY_MERKLE_ROOT:
                        return EMPTY_MERKLE_ROOT, None, EMPTY_MERKLE_ROOT
                    node = resolve(root_digest)
                    if relative_path == node.relative_path:
                        return node.left_digest, record(node), node.right_digest
                    if relative_path < node.relative_path:
                        lower, match, upper_left = split(
                            node.left_digest,
                            relative_path,
                        )
                        upper = compose(node, upper_left, node.right_digest)
                        return lower, match, upper
                    lower_right, match, upper = split(
                        node.right_digest,
                        relative_path,
                    )
                    lower = compose(node, node.left_digest, lower_right)
                    return lower, match, upper

                def emit(
                    root_digest: str,
                    *,
                    previous: bool,
                ) -> Iterable[tuple[InventoryRecord | None, InventoryRecord | None]]:
                    stack: list[_Node] = []
                    current = root_digest
                    while current != EMPTY_MERKLE_ROOT or stack:
                        while current != EMPTY_MERKLE_ROOT:
                            node = resolve(current)
                            stack.append(node)
                            current = node.left_digest
                        node = stack.pop()
                        item = record(node)
                        yield (item, None) if previous else (None, item)
                        current = node.right_digest

                def compare(
                    previous_digest: str,
                    successor_digest: str,
                ) -> Iterable[tuple[InventoryRecord | None, InventoryRecord | None]]:
                    if previous_digest == successor_digest:
                        return
                    if previous_digest == EMPTY_MERKLE_ROOT:
                        yield from emit(successor_digest, previous=False)
                        return
                    if successor_digest == EMPTY_MERKLE_ROOT:
                        yield from emit(previous_digest, previous=True)
                        return
                    previous_node = resolve(previous_digest)
                    successor_left, successor_record, successor_right = split(
                        successor_digest,
                        previous_node.relative_path,
                    )
                    yield from compare(previous_node.left_digest, successor_left)
                    previous_record = record(previous_node)
                    if successor_record is None:
                        yield previous_record, None
                    elif previous_record != successor_record:
                        yield previous_record, successor_record
                    yield from compare(previous_node.right_digest, successor_right)

                yield from compare(base_root_digest, current_root_digest)

        try:
            result = tuple(differences())
        except _StructuralDiffTooWideError:
            result = self._sqlite_differences(
                base_root_digest,
                current_root_digest,
            )
        return iter(result)

    def _sqlite_differences(
        self,
        base_root_digest: str,
        current_root_digest: str,
    ) -> tuple[tuple[InventoryRecord | None, InventoryRecord | None], ...]:
        """Compare rebuilt trees on disk, then authenticate every changed path.

        This bounded-memory fallback handles migration boundaries where equivalent
        records were rebuilt without persistent subtree sharing. It deliberately
        avoids decoding the complete inventory into Python. Missing graph nodes are
        rejected, and every reported difference is re-read through its authenticated
        Merkle search path before it is returned.
        """

        with self._connect() as connection:
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute("PRAGMA cache_size=-8192")
            connection.execute("PRAGMA mmap_size=0")
            if base_root_digest != EMPTY_MERKLE_ROOT:
                self._load_node(connection, base_root_digest)
            if current_root_digest != EMPTY_MERKLE_ROOT:
                self._load_node(connection, current_root_digest)

            def stage(label: str, root_digest: str) -> None:
                connection.execute(
                    f"CREATE TEMP TABLE {label}_reachable "
                    "(node_digest TEXT PRIMARY KEY) WITHOUT ROWID"
                )
                connection.execute(
                    f"CREATE TEMP TABLE {label}_inventory ("
                    "relative_path TEXT PRIMARY KEY, payload_json BLOB NOT NULL"
                    ") WITHOUT ROWID"
                )
                if root_digest == EMPTY_MERKLE_ROOT:
                    return
                connection.execute(
                    f"""
                    WITH RECURSIVE reachable(node_digest) AS (
                        VALUES (?)
                        UNION
                        SELECT CASE child.side
                                   WHEN 0 THEN node.left_digest
                                   ELSE node.right_digest
                               END
                        FROM reachable
                        JOIN inventory_nodes AS node
                          ON node.node_digest = reachable.node_digest
                        CROSS JOIN (
                            SELECT 0 AS side
                            UNION ALL
                            SELECT 1 AS side
                        ) AS child
                        WHERE CASE child.side
                                  WHEN 0 THEN node.left_digest
                                  ELSE node.right_digest
                              END != ?
                    )
                    INSERT INTO {label}_reachable (node_digest)
                    SELECT node_digest FROM reachable
                    """,
                    (root_digest, EMPTY_MERKLE_ROOT),
                )
                missing = connection.execute(
                    f"""
                    SELECT 1
                    FROM {label}_reachable AS reachable
                    LEFT JOIN inventory_nodes AS node
                      ON node.node_digest = reachable.node_digest
                    WHERE node.node_digest IS NULL
                    LIMIT 1
                    """
                ).fetchone()
                if missing is not None:
                    raise MerkleInventoryNodeMissingError(
                        "a referenced Merkle inventory node is missing"
                    )
                connection.execute(
                    f"""
                    INSERT INTO {label}_inventory (relative_path, payload_json)
                    SELECT node.relative_path, node.payload_json
                    FROM {label}_reachable AS reachable
                    JOIN inventory_nodes AS node
                      ON node.node_digest = reachable.node_digest
                    """
                )

            stage("base", base_root_digest)
            stage("current", current_root_digest)
            rows = tuple(
                connection.execute(
                    """
                    SELECT base.relative_path, base.payload_json, current.payload_json
                    FROM base_inventory AS base
                    LEFT JOIN current_inventory AS current
                      ON current.relative_path = base.relative_path
                    WHERE current.relative_path IS NULL
                       OR current.payload_json != base.payload_json
                    UNION ALL
                    SELECT current.relative_path, NULL, current.payload_json
                    FROM current_inventory AS current
                    LEFT JOIN base_inventory AS base
                      ON base.relative_path = current.relative_path
                    WHERE base.relative_path IS NULL
                    ORDER BY 1
                    """
                )
            )

        def decoded(raw: bytes | None) -> InventoryRecord | None:
            if raw is None:
                return None
            payload = json.loads(bytes(raw))
            if not isinstance(payload, dict):
                raise ValueError("Merkle inventory node payload is malformed")
            component = str(payload.get("component", ""))
            file_payload = payload.get("file")
            if not component or not isinstance(file_payload, dict):
                raise ValueError("Merkle inventory node payload is malformed")
            relative_path = str(file_payload.get("relative_path", ""))
            return InventoryRecord(relative_path, component, file_payload)

        changes: list[tuple[InventoryRecord | None, InventoryRecord | None]] = []
        for relative_path, base_raw, current_raw in rows:
            base = decoded(base_raw)
            current = decoded(current_raw)
            if base is not None and (
                base.relative_path != relative_path
                or self.find(base_root_digest, relative_path) != base
            ):
                raise ValueError("base Merkle difference path is not authenticated")
            if current is not None and (
                current.relative_path != relative_path
                or self.find(current_root_digest, relative_path) != current
            ):
                raise ValueError("current Merkle difference path is not authenticated")
            changes.append((base, current))
        return tuple(changes)

    def differences_from_records(
        self,
        base_records: Iterable[InventoryRecord],
        *,
        current_roots: Mapping[str, str],
    ) -> tuple[tuple[InventoryRecord | None, InventoryRecord | None], ...]:
        """Compare an authenticated legacy stream with current Merkle roots.

        This is the one-time bridge from a canonical-list saved package to a
        compact Merkle successor. Both inventories are staged in file-backed
        SQLite tables, so the number of Python objects retained is proportional
        only to the reported delta.
        """

        self.initialize()
        with self._connect() as connection:
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute("PRAGMA cache_size=-8192")
            connection.execute("PRAGMA mmap_size=0")
            connection.execute(
                """
                CREATE TEMP TABLE base_inventory (
                    relative_path TEXT PRIMARY KEY,
                    payload_json BLOB NOT NULL
                ) WITHOUT ROWID
                """
            )
            batch: list[tuple[str, bytes]] = []
            try:
                for record in base_records:
                    batch.append(
                        (
                            record.relative_path,
                            _encoded_record_payload(record),
                        )
                    )
                    if len(batch) >= 1_000:
                        connection.executemany(
                            "INSERT INTO base_inventory VALUES (?, ?)",
                            batch,
                        )
                        batch.clear()
                if batch:
                    connection.executemany(
                        "INSERT INTO base_inventory VALUES (?, ?)",
                        batch,
                    )
            except sqlite3.IntegrityError as error:
                raise ValueError("legacy inventory paths must be unique") from error

            connection.execute(
                """
                CREATE TEMP TABLE current_reachable (
                    node_digest TEXT PRIMARY KEY,
                    component TEXT NOT NULL
                ) WITHOUT ROWID
                """
            )
            connection.execute(
                """
                CREATE TEMP TABLE current_inventory (
                    relative_path TEXT PRIMARY KEY,
                    payload_json BLOB NOT NULL
                ) WITHOUT ROWID
                """
            )
            for component, root_digest in current_roots.items():
                if root_digest == EMPTY_MERKLE_ROOT:
                    continue
                self._load_node(connection, root_digest)
                connection.execute(
                    """
                    WITH RECURSIVE reachable(node_digest) AS (
                        VALUES (?)
                        UNION
                        SELECT CASE child.side
                                   WHEN 0 THEN node.left_digest
                                   ELSE node.right_digest
                               END
                        FROM reachable
                        JOIN inventory_nodes AS node
                          ON node.node_digest = reachable.node_digest
                        CROSS JOIN (
                            SELECT 0 AS side
                            UNION ALL
                            SELECT 1 AS side
                        ) AS child
                        WHERE CASE child.side
                                  WHEN 0 THEN node.left_digest
                                  ELSE node.right_digest
                              END != ?
                    )
                    INSERT INTO current_reachable (node_digest, component)
                    SELECT node_digest, ? FROM reachable
                    """,
                    (root_digest, EMPTY_MERKLE_ROOT, component),
                )
            missing = connection.execute(
                """
                SELECT 1
                FROM current_reachable AS reachable
                LEFT JOIN inventory_nodes AS node
                  ON node.node_digest = reachable.node_digest
                WHERE node.node_digest IS NULL
                LIMIT 1
                """
            ).fetchone()
            if missing is not None:
                raise MerkleInventoryNodeMissingError(
                    "a referenced Merkle inventory node is missing"
                )
            try:
                connection.execute(
                    """
                    INSERT INTO current_inventory (relative_path, payload_json)
                    SELECT node.relative_path, node.payload_json
                    FROM current_reachable AS reachable
                    JOIN inventory_nodes AS node
                      ON node.node_digest = reachable.node_digest
                    """
                )
            except sqlite3.IntegrityError as error:
                raise ValueError("current Merkle inventory paths are not unique") from error

            rows = tuple(
                connection.execute(
                    """
                    SELECT base.relative_path, base.payload_json, current.payload_json
                    FROM base_inventory AS base
                    LEFT JOIN current_inventory AS current
                      ON current.relative_path = base.relative_path
                    WHERE current.relative_path IS NULL
                       OR current.payload_json != base.payload_json
                    UNION ALL
                    SELECT current.relative_path, NULL, current.payload_json
                    FROM current_inventory AS current
                    LEFT JOIN base_inventory AS base
                      ON base.relative_path = current.relative_path
                    WHERE base.relative_path IS NULL
                    ORDER BY 1
                    """
                )
            )

        def decoded(raw: bytes | None) -> InventoryRecord | None:
            if raw is None:
                return None
            payload = json.loads(bytes(raw))
            if not isinstance(payload, dict):
                raise ValueError("inventory node payload is malformed")
            component = str(payload.get("component", ""))
            file_payload = payload.get("file")
            if not component or not isinstance(file_payload, dict):
                raise ValueError("inventory node payload is malformed")
            return InventoryRecord(
                str(file_payload.get("relative_path", "")),
                component,
                file_payload,
            )

        changes: list[tuple[InventoryRecord | None, InventoryRecord | None]] = []
        for relative_path, base_raw, current_raw in rows:
            base = decoded(base_raw)
            current = decoded(current_raw)
            if base is not None and base.relative_path != relative_path:
                raise ValueError("legacy difference path is malformed")
            if current is not None:
                current_root = current_roots.get(current.component)
                if (
                    current.relative_path != relative_path
                    or current_root is None
                    or self.find(current_root, relative_path) != current
                ):
                    raise ValueError("current Merkle difference path is not authenticated")
            changes.append((base, current))
        return tuple(changes)
    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    def _build_component(
        self,
        connection: sqlite3.Connection,
        records: list[InventoryRecord],
    ) -> str:
        if not records:
            return EMPTY_MERKLE_ROOT
        priorities = [_priority(item.relative_path) for item in records]
        left = [-1] * len(records)
        right = [-1] * len(records)
        stack: list[int] = []
        for index, priority in enumerate(priorities):
            previous = -1
            while stack and priorities[stack[-1]] > priority:
                previous = stack.pop()
            if stack:
                right[stack[-1]] = index
            if previous >= 0:
                left[index] = previous
            stack.append(index)
        root_index = stack[0]
        digests: dict[int, str] = {}
        pending = [(root_index, False)]
        rows: list[tuple[str, str, str, bytes, str, str]] = []
        while pending:
            index, visited = pending.pop()
            if not visited:
                pending.append((index, True))
                if right[index] >= 0:
                    pending.append((right[index], False))
                if left[index] >= 0:
                    pending.append((left[index], False))
                continue
            record = records[index]
            payload = {
                "component": record.component,
                "file": dict(record.payload),
            }
            left_digest = digests.get(left[index], EMPTY_MERKLE_ROOT)
            right_digest = digests.get(right[index], EMPTY_MERKLE_ROOT)
            digest = _node_digest(
                record.relative_path,
                priorities[index],
                payload,
                left_digest,
                right_digest,
            )
            digests[index] = digest
            rows.append(
                (
                    digest,
                    record.relative_path,
                    priorities[index],
                    canonical_json_bytes(payload),
                    left_digest,
                    right_digest,
                )
            )
        connection.executemany(
            """
            INSERT OR IGNORE INTO inventory_nodes (
                node_digest, relative_path, priority, payload_json,
                left_digest, right_digest
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        return digests[root_index]

    def _insert(
        self,
        connection: sqlite3.Connection,
        root_digest: str,
        record: InventoryRecord,
    ) -> str:
        priority = _priority(record.relative_path)
        if root_digest == EMPTY_MERKLE_ROOT:
            return self._store_node(
                connection,
                record.relative_path,
                priority,
                {"component": record.component, "file": dict(record.payload)},
                EMPTY_MERKLE_ROOT,
                EMPTY_MERKLE_ROOT,
            )
        node = self._load_node(connection, root_digest)
        if record.relative_path == node.relative_path:
            return self._store_node(
                connection,
                record.relative_path,
                priority,
                {"component": record.component, "file": dict(record.payload)},
                node.left_digest,
                node.right_digest,
            )
        if priority < node.priority:
            left, right = self._split(connection, root_digest, record.relative_path)
            return self._store_node(
                connection,
                record.relative_path,
                priority,
                {"component": record.component, "file": dict(record.payload)},
                left,
                right,
            )
        if record.relative_path < node.relative_path:
            left = self._insert(connection, node.left_digest, record)
            return self._store_node(
                connection,
                node.relative_path,
                node.priority,
                node.payload,
                left,
                node.right_digest,
            )
        right = self._insert(connection, node.right_digest, record)
        return self._store_node(
            connection,
            node.relative_path,
            node.priority,
            node.payload,
            node.left_digest,
            right,
        )

    def _delete(
        self,
        connection: sqlite3.Connection,
        root_digest: str,
        relative_path: str,
    ) -> str:
        if root_digest == EMPTY_MERKLE_ROOT:
            return root_digest
        node = self._load_node(connection, root_digest)
        if relative_path == node.relative_path:
            return self._merge(connection, node.left_digest, node.right_digest)
        if relative_path < node.relative_path:
            left = self._delete(connection, node.left_digest, relative_path)
            if left == node.left_digest:
                return root_digest
            return self._store_node(
                connection,
                node.relative_path,
                node.priority,
                node.payload,
                left,
                node.right_digest,
            )
        right = self._delete(connection, node.right_digest, relative_path)
        if right == node.right_digest:
            return root_digest
        return self._store_node(
            connection,
            node.relative_path,
            node.priority,
            node.payload,
            node.left_digest,
            right,
        )

    def _delete_prefix(
        self,
        connection: sqlite3.Connection,
        root_digest: str,
        prefix: str,
    ) -> str:
        before, at_or_after = self._split(connection, root_digest, prefix)
        _discarded, after = self._split(connection, at_or_after, prefix + chr(0x10FFFF))
        return self._merge(connection, before, after)

    def _split(
        self,
        connection: sqlite3.Connection,
        root_digest: str,
        key: str,
    ) -> tuple[str, str]:
        if root_digest == EMPTY_MERKLE_ROOT:
            return EMPTY_MERKLE_ROOT, EMPTY_MERKLE_ROOT
        node = self._load_node(connection, root_digest)
        if node.relative_path < key:
            left_of_right, right = self._split(connection, node.right_digest, key)
            left = self._store_node(
                connection,
                node.relative_path,
                node.priority,
                node.payload,
                node.left_digest,
                left_of_right,
            )
            return left, right
        left, right_of_left = self._split(connection, node.left_digest, key)
        right = self._store_node(
            connection,
            node.relative_path,
            node.priority,
            node.payload,
            right_of_left,
            node.right_digest,
        )
        return left, right

    def _merge(
        self,
        connection: sqlite3.Connection,
        left_digest: str,
        right_digest: str,
    ) -> str:
        if left_digest == EMPTY_MERKLE_ROOT:
            return right_digest
        if right_digest == EMPTY_MERKLE_ROOT:
            return left_digest
        left = self._load_node(connection, left_digest)
        right = self._load_node(connection, right_digest)
        if left.priority < right.priority:
            merged = self._merge(connection, left.right_digest, right_digest)
            return self._store_node(
                connection,
                left.relative_path,
                left.priority,
                left.payload,
                left.left_digest,
                merged,
            )
        merged = self._merge(connection, left_digest, right.left_digest)
        return self._store_node(
            connection,
            right.relative_path,
            right.priority,
            right.payload,
            merged,
            right.right_digest,
        )

    def _store_node(
        self,
        connection: sqlite3.Connection,
        relative_path: str,
        priority: str,
        payload: Mapping[str, object],
        left_digest: str,
        right_digest: str,
    ) -> str:
        digest = _node_digest(
            relative_path,
            priority,
            payload,
            left_digest,
            right_digest,
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO inventory_nodes (
                node_digest, relative_path, priority, payload_json,
                left_digest, right_digest
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                digest,
                relative_path,
                priority,
                canonical_json_bytes(payload),
                left_digest,
                right_digest,
            ),
        )
        return digest

    def _load_node(self, connection: sqlite3.Connection, digest: str) -> _Node:
        row = connection.execute(
            """
            SELECT relative_path, priority, payload_json, left_digest, right_digest
            FROM inventory_nodes WHERE node_digest = ?
            """,
            (digest,),
        ).fetchone()
        if row is None:
            raise MerkleInventoryNodeMissingError("Merkle inventory node is missing")
        relative_path, priority, payload_json, left_digest, right_digest = row
        payload = json.loads(bytes(payload_json))
        if not isinstance(payload, dict):
            raise ValueError("Merkle inventory node payload is malformed")
        expected = _node_digest(
            str(relative_path),
            str(priority),
            payload,
            str(left_digest),
            str(right_digest),
        )
        if expected != digest:
            raise ValueError("Merkle inventory node digest is invalid")
        return _Node(
            digest=digest,
            relative_path=str(relative_path),
            priority=str(priority),
            payload=payload,
            left_digest=str(left_digest),
            right_digest=str(right_digest),
        )


def _encoded_record_payload(record: InventoryRecord) -> bytes:
    if record.encoded_payload is None:
        return canonical_json_bytes(
            {
                "component": record.component,
                "file": dict(record.payload),
            }
        )
    return (
        b'{"component":'
        + json.dumps(
            record.component,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        + b',"file":'
        + record.encoded_payload
        + b"}\n"
    )


def calculate_merkle_roots(
    records: Iterable[InventoryRecord],
    *,
    components: Iterable[str],
) -> dict[str, str]:
    """Calculate deterministic roots without persisting the authenticated nodes."""

    grouped: dict[str, list[InventoryRecord]] = {
        component: [] for component in components
    }
    for record in records:
        grouped.setdefault(record.component, []).append(record)
    return {
        component: _calculate_component_root(items)
        for component, items in grouped.items()
    }


def _calculate_component_root(records: list[InventoryRecord]) -> str:
    if not records:
        return EMPTY_MERKLE_ROOT
    ordered = sorted(records, key=lambda item: item.relative_path)
    if len({item.relative_path for item in ordered}) != len(ordered):
        raise ValueError("Merkle inventory paths must be unique")
    priorities = [_priority(item.relative_path) for item in ordered]
    left = [-1] * len(ordered)
    right = [-1] * len(ordered)
    stack: list[int] = []
    for index, priority in enumerate(priorities):
        previous = -1
        while stack and priorities[stack[-1]] > priority:
            previous = stack.pop()
        if stack:
            right[stack[-1]] = index
        if previous >= 0:
            left[index] = previous
        stack.append(index)
    root_index = stack[0]
    digests: dict[int, str] = {}
    pending = [(root_index, False)]
    while pending:
        index, visited = pending.pop()
        if not visited:
            pending.append((index, True))
            if right[index] >= 0:
                pending.append((right[index], False))
            if left[index] >= 0:
                pending.append((left[index], False))
            continue
        record = ordered[index]
        digests[index] = _node_digest(
            record.relative_path,
            priorities[index],
            {"component": record.component, "file": dict(record.payload)},
            digests.get(left[index], EMPTY_MERKLE_ROOT),
            digests.get(right[index], EMPTY_MERKLE_ROOT),
        )
    return digests[root_index]


def _priority(relative_path: str) -> str:
    return hashlib.sha256(
        b"ragi-merkle-treap-priority.v1\0" + relative_path.encode("utf-8")
    ).hexdigest()


def _node_digest(
    relative_path: str,
    priority: str,
    payload: Mapping[str, object],
    left_digest: str,
    right_digest: str,
) -> str:
    return canonical_digest(
        {
            "schema_version": MERKLE_INVENTORY_SCHEME,
            "relative_path": relative_path,
            "priority": priority,
            "payload": dict(payload),
            "left_digest": left_digest,
            "right_digest": right_digest,
        }
    )


__all__ = [
    "EMPTY_MERKLE_ROOT",
    "MERKLE_INVENTORY_SCHEME",
    "InventoryRecord",
    "MerkleInventoryNodeMissingError",
    "MerkleInventoryStore",
    "calculate_merkle_roots",
]
