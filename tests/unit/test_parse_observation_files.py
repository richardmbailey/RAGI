"""Physical grouping must retain the names, order and exact bytes of the parser records."""

import json
from pathlib import Path

import pytest

from super_rag.ingestion import observation_files as files
from super_rag.ingestion.cli import main


def example(n=4):
    return {
        f"observation-{i:08d}.json": json.dumps(
            {"page_index": i, "text": "μg\nCO₂ — λ", "score": "0.0100"},
            ensure_ascii=False,
        ).encode()
        for i in reversed(range(n))
    }


@pytest.mark.parametrize("ending", [b"\n", b""])
def test_thousands_of_observations_need_one_filename_and_reopen_exactly(tmp_path, ending):
    rows = {k: raw + ending for k, raw in example(3200).items()}
    other = {"document-ir.json": b"{}", "observation-index.txt": b"unchanged"}
    compact = files.group_observations({**other, **rows})
    assert len(compact) == 3 and all(compact[k] == v for k, v in other.items())
    raw = compact[files.GROUP]
    assert raw == files.group_observations(dict(sorted(rows.items())))[files.GROUP]
    (tmp_path / files.GROUP).write_bytes(raw)
    opened = files.read_group(tmp_path)
    assert opened == rows and list(opened) == sorted(rows)
    assert len(raw) < sum(map(len, rows.values())) + len(rows) + 200


@pytest.mark.parametrize("mutation", ["byte", "extra", "short", "reordered", "rename", "mixed"])
def test_fail_closed_on_changed_or_ambiguous_groups(tmp_path, mutation):
    rows = example()
    raw = files.group_observations(rows)[files.GROUP]
    header, a, b, *rest = raw.split(b"\n")
    damaged = {
        "byte": raw.replace(b"0.0100", b"0.0200", 1),
        "extra": raw + b"{}\n",
        "short": raw[:-1],
        "reordered": b"\n".join([header, b, a, *rest]),
        "rename": b"bad header\n" + raw.split(b"\n", 1)[1],
        "mixed": raw,
    }
    (tmp_path / files.GROUP).write_bytes(damaged[mutation])
    if mutation == "mixed":
        (tmp_path / next(iter(rows))).write_bytes(next(iter(rows.values())))
    with pytest.raises(ValueError):
        files.read_group(tmp_path)


def test_ordinary_older_directories_are_unchanged_and_symlinks_cannot_supply_records(tmp_path):
    rows = example()
    for k, v in rows.items():
        (tmp_path / k).write_bytes(v)
    assert files.read_group(tmp_path) is None
    clean = tmp_path / "other"
    clean.mkdir()
    (clean / files.GROUP).symlink_to(tmp_path / next(iter(rows)))
    with pytest.raises((OSError, ValueError)):
        files.read_group(clean)


def test_parser_comparison_reads_both_formats_and_detects_corruption(tmp_path, capsys):
    original = (Path(__file__).resolve().parents[1] / "fixtures" / "document_reconstruction"
                / "v1" / "golden" / "born-digital-simple")
    arguments = ["compare-routes", "--observations-dir"]
    assert main([*arguments, str(original)]) == 0
    old = capsys.readouterr().out
    records = {p.name: p.read_bytes() for p in original.glob("observation-*.json")}
    path = tmp_path / files.GROUP
    path.write_bytes(files.group_observations(records)[files.GROUP])
    assert main([*arguments, str(tmp_path)]) == 0
    assert capsys.readouterr().out == old
    path.write_bytes(path.read_bytes()[:-5])
    assert main([*arguments, str(tmp_path)]) == 2
    assert "observation count or content changed" in capsys.readouterr().err


def test_sparse_multiline_and_above_bound_records_keep_their_individual_files(monkeypatch, tmp_path):
    rows = example()
    raw = files.group_observations(rows)[files.GROUP]
    for originals in (
        example(1), dict(list(rows.items())[:2]),
        {**rows, "observation-00000000.json": b"{\n}"},
        {**rows, "observation-00000000.json": b"{}\n"},
    ):
        assert files.group_observations(originals) == originals
    (tmp_path / files.GROUP).write_bytes(raw)
    monkeypatch.setattr(files, "MAX_BYTES", len(raw) - 1)
    assert files.group_observations(rows) == rows
    with pytest.raises(ValueError):
        files.read_group(tmp_path)
    monkeypatch.setattr(files, "MAX_BYTES", len(raw))
    monkeypatch.setattr(files, "MAX_RECORDS", len(rows) - 1)
    assert files.group_observations(rows) == rows
    with pytest.raises(ValueError):
        files.read_group(tmp_path)
