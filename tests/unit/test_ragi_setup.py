"""Exercise the public launcher with isolated substitutes for external tools."""

from __future__ import annotations

import json
import os
import pty
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.check_release import EXAMPLES_DIGEST

PROJECT = Path(__file__).resolve().parents[2]
EMBEDDING_MODEL = "qwen3-embedding:4b-q8_0"
EMBEDDING_DIGEST = "357d756ba8e5a3f26040d5e61c78f889c9f81f75b1d8b087855daa4432a5d9d3"

FAKE_TOOLS = """\
import json
import os
import sys
from pathlib import Path

tool = Path(sys.argv[1]).name
args = sys.argv[2:]
state = Path(os.environ['TEST_STATE'])
tool_directory = Path(os.environ['TEST_BIN'])
root = Path.cwd()

def install(name, directory=tool_directory):
    directory.mkdir(parents=True, exist_ok=True)
    executable = directory / name
    if not executable.exists():
        executable.symlink_to(state / 'external-tool')

def record(*event):
    with (state / 'actions.jsonl').open('a') as log:
        log.write(json.dumps(event) + '\\n')

if tool == 'curl':
    url = args[-1]
    if url == 'https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh':
        record('homebrew-download')
        print('exec fake-homebrew-installer')
    elif url == 'http://127.0.0.1:11434/api/tags':
        if not (state / 'ollama-serving').exists():
            raise SystemExit(7)
        models = []
        if (state / 'embedding-digest').exists():
            model = os.environ['TEST_EMBEDDING_MODEL']
            models.append({'name': model, 'model': model,
                           'digest': (state / 'embedding-digest').read_text()})
        print(json.dumps({'models': models}))
    else:
        record('unexpected-curl', *args)
        raise SystemExit(2)
elif tool == 'fake-homebrew-installer':
    record('homebrew-install')
    install('brew')
elif tool == 'brew':
    record('brew', *args)
    if args[0] != 'install':
        raise SystemExit(2)
    commands = {'poppler': ('pdftotext', 'pdftoppm', 'pdfinfo', 'pdfimages', 'pdfdetach')}
    for name in args[1:]:
        if not name.startswith('-'):
            for command in commands.get(name, (name,)):
                install(command)
elif tool == 'uv':
    record('uv', *args)
    if args[0] != 'sync':
        raise SystemExit(2)
    project_environment = Path(os.environ['UV_PROJECT_ENVIRONMENT'])
    if project_environment != root / '.venv':
        raise SystemExit('uv was not confined to the extracted folder')
    project_environment.mkdir(exist_ok=True)
    (project_environment / 'pyvenv.cfg').touch()
    if (state / 'uv-fail').exists():
        print('simulated dependency download failure', file=sys.stderr)
        raise SystemExit(1)
    target = project_environment / 'bin'
    for name in ('python', 'super-rag-ragi'):
        install(name, target)
    (state / 'runtime-import-fail').unlink(missing_ok=True)
    if not (state / 'incomplete-upgrade').exists():
        for flag in ('older-python', 'missing-waitid'):
            (state / flag).unlink(missing_ok=True)
elif tool == 'ollama':
    record('ollama', *args)
    if args == ['serve']:
        (state / 'ollama-serving').touch()
    elif args == ['pull', os.environ['TEST_EMBEDDING_MODEL']]:
        (state / 'embedding-digest').write_text(os.environ['TEST_EMBEDDING_DIGEST'])
    else:
        raise SystemExit(2)
elif tool == 'codex':
    if args == ['login', 'status']:
        (state / 'codex-status-probed').touch()
        if (state / 'codex-status-error').exists():
            print('private status output', file=sys.stderr)
            raise SystemExit(2)
        if not (state / 'codex-login').exists():
            print('Not logged in', file=sys.stderr)
        raise SystemExit(0 if (state / 'codex-login').exists() else 1)
    record('codex', *args)
    if args != ['login']:
        raise SystemExit(2)
    (state / 'codex-login').touch()
elif tool == 'python':
    if args[0] == 'scripts/install_examples.py':
        if Path(args[1]) != root or Path(args[2]) != Path(str(root) + '-example-library'):
            raise SystemExit('launcher supplied the wrong source or library path')
        record('example-check')
        if Path(args[0]).is_file():
            os.execv(sys.executable, [sys.executable, *args])
    elif args[0] == '-' and len(args) == 2:
        assert 'PdfToolCompatibility' in sys.stdin.read()
        print('original')
    elif args[0] == '-c' and 'require_web_dependencies' in args[1]:
        if (state / 'runtime-import-fail').exists():
            raise SystemExit(1)
        # Exercise the launcher's real interpreter check without importing the app.
        if (state / 'older-python').exists():
            sys.version_info = (3, 12, 12)
        if (state / 'missing-waitid').exists() and hasattr(os, 'waitid'):
            del os.waitid
        exec(args[1].split('from super_rag.ragi.cli', 1)[0])
    else:
        os.execv(sys.executable, [sys.executable, *args])
elif tool == 'lsof':
    pass
elif tool == 'super-rag-ragi':
    record('launch',
           os.environ.get('RAGI_SAVED_BODY_ROOT'), os.environ.get('RAGI_OLLAMA_AUTOSTART'), *args)
elif tool not in {'pdftotext', 'pdftoppm', 'pdfinfo', 'pdfimages', 'pdfdetach', 'tesseract'}:
    raise SystemExit(f'unexpected tool: {tool}')
"""


class ReleaseLauncher:
    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path.resolve() / "Extracted RAGI"
        self.root.mkdir()
        self.library = Path(str(self.root) + "-example-library")
        self.home = tmp_path / "isolated-home"
        self.home.mkdir()
        self.state = tmp_path / "test-state"
        self.state.mkdir()
        self.bin = tmp_path / "fake-tools"
        self.bin.mkdir()
        self.launcher = self.root / "Start-RAGI.command"
        shutil.copyfile(PROJECT / self.launcher.name, self.launcher)
        setup = (PROJECT / "setup.sh").read_text()
        # Keep discovery confined to our test PATH, including on Macs with Homebrew.
        (self.root / "setup.sh").write_text(setup + "\nragi_setup_paths() { :; }\n")

        dispatch = self.state / "fake_tools.py"
        dispatch.write_text(FAKE_TOOLS)
        self.tool = self.state / "external-tool"
        self.tool.write_text(
            f'#!/bin/bash\nexec {shlex.quote(sys.executable)} {shlex.quote(str(dispatch))} "$0" "$@"\n'
        )
        self.tool.chmod(0o755)
        shutil.copyfile(PROJECT / "run.sh", self.root / "run.sh")
        (self.root / "examples").mkdir()
        (self.root / "pyproject.toml").touch()
        (self.root / "src/super_rag").mkdir(parents=True)
        self.add_tool("lsof")
        for name in ("curl", "fake-homebrew-installer"):
            self.add_tool(name)
        for name in ("bash", "cat", "dirname", "grep", "mkdir", "nohup", "sleep", "uname", "tr"):
            executable = shutil.which(name, path="/usr/bin:/bin")
            assert executable is not None, name
            (self.bin / name).symlink_to(executable)

    def add_tool(self, name: str) -> None:
        (self.bin / name).symlink_to(self.tool)

    def add_runtime(self) -> None:
        destination = self.root / ".venv/bin"
        destination.mkdir(parents=True)
        for name in ("python", "super-rag-ragi"):
            (destination / name).symlink_to(self.tool)

    def make_ready(self) -> None:
        self.add_runtime()
        for name in (
            "brew",
            "uv",
            "ollama",
            "codex",
            "pdftotext",
            "pdftoppm",
            "pdfinfo",
            "pdfimages",
            "pdfdetach",
            "tesseract",
        ):
            self.add_tool(name)
        (self.state / "ollama-serving").touch()
        (self.state / "codex-login").touch()
        (self.state / "embedding-digest").write_text(EMBEDDING_DIGEST)

    @property
    def actions(self) -> list[list[str | None]]:
        log = self.state / "actions.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def launch(
        self, response: bytes | None = None, *args: str, inherit_library: bool = True
    ) -> subprocess.CompletedProcess[str]:
        arguments = ("/bin/bash", str(self.launcher), *args)
        options = dict(
            cwd=self.home,
            env={
                "HOME": str(self.home),
                "PATH": str(self.bin),
                "TEST_STATE": str(self.state),
                "TEST_BIN": str(self.bin),
                "TEST_EMBEDDING_MODEL": EMBEDDING_MODEL,
                "TEST_EMBEDDING_DIGEST": EMBEDDING_DIGEST,
                "SUPER_RAG_LIBRARY_ROOT": str(self.home / "unrelated-library"),
                "RAGI_SAVED_BODY_ROOT": str(self.home / "unrelated-saved-bodies"),
            },
            capture_output=True,
            text=True,
            timeout=20,
        )
        if not inherit_library:
            options["env"].pop("SUPER_RAG_LIBRARY_ROOT")
            options["env"].pop("RAGI_SAVED_BODY_ROOT")
        if response is None:
            # Even an affirmative reply piped from a file must not authorize setup.
            return subprocess.run(arguments, input="yes\nyes\n", **options)
        terminal, input_device = pty.openpty()
        try:
            os.write(terminal, response)
            return subprocess.run(arguments, stdin=input_device, **options)
        finally:
            os.close(input_device)
            os.close(terminal)

    def assert_launched(self) -> None:
        assert self.actions[-2:] == [
            ["example-check"],
            [
                "launch",
                None,
                "off",
                "serve",
                "--root",
                str(self.library),
                "--application-profile",
                "ragi-application-v0.42",
                "--codex-client-admission",
                "compatible-revision",
                "--evidence-lane-profile",
                "ragi-evidence-lanes-utility-seed-production.v1",
                "--pdf-extractor",
                "original",
            ],
        ]


def test_ready_release_launches_without_installing_or_signing_in(tmp_path: Path) -> None:
    app = ReleaseLauncher(tmp_path)
    app.make_ready()

    result = app.launch()

    assert result.returncode == 0, result.stdout + result.stderr
    assert (app.state / "codex-status-probed").is_file()
    assert len(app.actions) == 2
    app.assert_launched()


def test_uncertain_sign_in_does_not_suggest_changing_the_account(tmp_path: Path) -> None:
    app = ReleaseLauncher(tmp_path)
    app.make_ready()
    (app.state / "codex-status-error").touch()

    result = app.launch(b"yes\n")

    assert result.returncode == 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "could not confirm" in output
    assert "private status output" not in output
    assert "Open Codex sign-in" not in output
    assert ["codex", "login"] not in app.actions
    app.assert_launched()


def test_clean_mac_can_install_missing_tools_and_sign_in_with_consent(tmp_path: Path) -> None:
    app = ReleaseLauncher(tmp_path)

    result = app.launch(b"yes\nyes\n")

    assert result.returncode == 0, result.stdout + result.stderr
    assert app.actions[:2] == [["homebrew-download"], ["homebrew-install"]]
    installed = {name for action in app.actions if action[0] == "brew" for name in action[2:]}
    assert {"uv", "ollama", "codex", "poppler", "tesseract"} <= installed
    assert ["uv", "sync", "--python", "3.13", "--frozen", "--extra", "web"] in app.actions
    assert ["ollama", "serve"] in app.actions
    assert ["ollama", "pull", EMBEDDING_MODEL] in app.actions
    assert ["codex", "login"] in app.actions
    app.assert_launched()


@pytest.mark.parametrize("response", [b"no\n", b"\x04", None], ids=["decline", "eof", "headless"])
def test_launch_without_consent_leaves_missing_dependencies_untouched(
    tmp_path: Path, response: bytes | None
) -> None:
    app = ReleaseLauncher(tmp_path)
    for name in ("uv", "ollama", "codex"):
        app.add_tool(name)
    (app.state / "ollama-serving").touch()

    result = app.launch(response)

    assert result.returncode != 0, result.stdout + result.stderr
    assert app.actions == []
    assert not (app.root / ".venv").exists()
    assert not (app.library).exists()


def test_dependency_failure_can_resume_without_reinstalling_tools(tmp_path: Path) -> None:
    app = ReleaseLauncher(tmp_path)
    failure_marker = app.state / "uv-fail"
    failure_marker.touch()

    failed = app.launch(b"yes\n")

    assert failed.returncode != 0, failed.stdout + failed.stderr
    assert "simulated dependency download failure" in failed.stderr
    assert (app.root / ".venv/pyvenv.cfg").is_file()
    assert all(action[0] not in {"example-check", "launch"} for action in app.actions)
    first_attempt = len(app.actions)
    failure_marker.unlink()

    resumed = app.launch(b"yes\nno\n")

    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert all(
        action[0] not in {"homebrew-download", "homebrew-install", "brew", "codex"}
        for action in app.actions[first_attempt:]
    )
    assert ["uv", "sync", "--python", "3.13", "--frozen", "--extra", "web"] in app.actions[first_attempt:]
    app.assert_launched()


def test_matching_tag_with_wrong_digest_is_reported_without_replacing_it(tmp_path: Path) -> None:
    app = ReleaseLauncher(tmp_path)
    app.make_ready()
    (app.bin / "tesseract").unlink()
    wrong_digest = "0" * 64
    digest_file = app.state / "embedding-digest"
    digest_file.write_text(wrong_digest)

    result = app.launch(b"yes\n")

    assert result.returncode == 0, result.stdout + result.stderr
    output = (result.stdout + result.stderr).lower()
    assert EMBEDDING_MODEL in output
    assert any(word in output for word in ("digest", "different", "incompatible", "identity"))
    assert digest_file.read_text() == wrong_digest
    assert app.actions[:-2] == [["brew", "install", "tesseract"]]
    app.assert_launched()


@pytest.mark.parametrize("flag", ["older-python", "missing-waitid"])
@pytest.mark.parametrize("args", [(), ("--application-profile", "ragi-application-v0.41")])
def test_pdf_worker_requires_compatible_python_before_launch(
    tmp_path: Path, flag: str, args: tuple[str, ...],
) -> None:
    app = ReleaseLauncher(tmp_path)
    app.make_ready()
    (app.root / ".venv/pyvenv.cfg").touch()
    (app.state / flag).touch()
    declined = app.launch(b"no\n", *args)
    assert declined.returncode != 0
    assert "Python 3.13" in declined.stdout
    assert app.actions == []
    assert (app.state / flag).exists()
    repaired = app.launch(b"yes\n", *args)
    assert repaired.returncode == 0, repaired.stdout + repaired.stderr
    assert app.actions[0] == ["uv", "sync", "--python", "3.13", "--frozen", "--extra", "web"]
    assert app.actions[-1][0] == "launch"


def test_incompatible_python_after_sync_never_reaches_the_library(tmp_path: Path) -> None:
    app = ReleaseLauncher(tmp_path)
    app.make_ready()
    (app.root / ".venv/pyvenv.cfg").touch()
    (app.state / "missing-waitid").touch()
    (app.state / "incomplete-upgrade").touch()
    result = app.launch(b"yes\n")
    assert result.returncode != 0
    assert "Python 3.13" in result.stderr
    assert [a[0] for a in app.actions] == ["uv"]
    assert not app.library.exists()


def test_runtime_with_executables_but_failed_import_is_repaired_with_consent(
    tmp_path: Path,
) -> None:
    app = ReleaseLauncher(tmp_path)
    app.make_ready()
    (app.root / ".venv/pyvenv.cfg").touch()
    (app.state / "runtime-import-fail").touch()

    declined = app.launch(b"no\n")

    assert declined.returncode != 0, declined.stdout + declined.stderr
    assert app.actions == []

    repaired = app.launch(b"yes\n")

    assert repaired.returncode == 0, repaired.stdout + repaired.stderr
    assert app.actions[:-2] == [["uv", "sync", "--python", "3.13", "--frozen", "--extra", "web"]]
    app.assert_launched()


@pytest.mark.parametrize("model_still_present", [True, False], ids=["ready", "missing"])
def test_prior_service_approval_allows_restart_without_model_download(
    tmp_path: Path, model_still_present: bool
) -> None:
    app = ReleaseLauncher(tmp_path)
    app.make_ready()
    service = app.state / "ollama-serving"
    service.unlink()

    first = app.launch(b"yes\n")

    assert first.returncode == 0, first.stdout + first.stderr
    assert app.actions[:-2] == [["ollama", "serve"]]
    app.assert_launched()
    first_attempt = len(app.actions)
    service.unlink()
    if not model_still_present:
        (app.state / "embedding-digest").unlink()

    restarted = app.launch()

    assert restarted.returncode == 0, restarted.stdout + restarted.stderr
    assert service.exists()
    assert app.actions[first_attempt:-2] == [["ollama", "serve"]]
    if model_still_present:
        assert "[y/N]" not in restarted.stdout
    else:
        assert "Semantic search is unavailable" in restarted.stderr
    app.assert_launched()


@pytest.mark.parametrize(
    "reasoning_preference",
    ['{"provider":"ollama","model":"custom:latest"}', "broken JSON"],
    ids=["ollama", "unreadable"],
)
def test_saved_reasoning_preference_skips_codex_installation(
    tmp_path: Path, reasoning_preference: str
) -> None:
    app = ReleaseLauncher(tmp_path)
    app.make_ready()
    (app.bin / "codex").unlink()
    (app.bin / "tesseract").unlink()
    settings = app.library / "state/reasoning-model.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(reasoning_preference)

    result = app.launch(b"yes\n")

    assert result.returncode == 0, result.stdout + result.stderr
    assert settings.read_text() == reasoning_preference
    assert app.actions[:-2] == [["brew", "install", "tesseract"]]
    app.assert_launched()


@pytest.mark.parametrize("response", [b"no\n\x04", None], ids=["interactive", "headless"])
def test_launch_without_consent_opens_existing_library_without_changing_user_work(
    tmp_path: Path,
    response: bytes | None,
) -> None:
    app = ReleaseLauncher(tmp_path)
    app.add_runtime()
    app.add_tool("codex")
    (app.root / "scripts").mkdir()
    shutil.copyfile(
        PROJECT / "scripts/install_examples.py",
        app.root / "scripts/install_examples.py",
    )
    shutil.copyfile(PROJECT / "scripts/check_release.py", app.root / "scripts/check_release.py")
    library = app.library
    entries = {
        "state/ragi-examples.json": json.dumps(
            {
                "schema": "ragi-examples.v1",
                "catalogue_sha256": EXAMPLES_DIGEST,
            }
        ).encode(),
        "state/reasoning-model.json": b'{"provider":"ollama","model":"custom:latest"}',
        "state/wiki-settings.json": b'{"automatic_updates":false}',
        "saved-topics/existing-topic": b"recipient's saved topic",
        "chats/existing-chat": b"recipient's saved conversation",
    }
    for location, contents in entries.items():
        path = library / location
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)

    result = app.launch(response)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Opening the existing example library." in result.stdout
    assert not (app.state / "codex-status-probed").exists()
    assert {
        path.relative_to(library).as_posix(): path.read_bytes()
        for path in library.rglob("*")
        if path.is_file()
    } == entries
    assert len(app.actions) == 2
    app.assert_launched()


def test_changing_only_the_library_keeps_the_same_server_options(tmp_path: Path) -> None:
    app = ReleaseLauncher(tmp_path)
    app.make_ready()
    bundled = app.launch()
    assert bundled.returncode == 0, bundled.stderr
    app.assert_launched()
    assert "127.0.0.1:8765" in bundled.stdout
    bundled_args = app.actions[-1][3:]

    # Exercise a regular checkout without a distributed corpus or example installer.
    (app.root / "examples").rmdir()
    library = tmp_path / "full library"
    library.mkdir()
    (app.root / ".ragi-library-root").write_text(str(library))
    shared = app.launch(inherit_library=False)
    assert shared.returncode == 0, shared.stderr
    assert len(app.actions) == 3
    assert app.actions[-1][3:] == [
        str(library) if value == str(app.library) else value
        for value in bundled_args
    ]
    assert "127.0.0.1:8765" in shared.stdout

    # A deliberate root override selects the intended library once.
    direct = app.launch(None, "--root", str(library), "--port", "8775", inherit_library=False)
    assert direct.returncode == 0, direct.stderr
    args = app.actions[-1][3:]
    assert args.count("--root") == 1 and args[args.index("--root") + 1] == str(library)
    assert "127.0.0.1:8775" in direct.stdout

def test_an_explicit_root_can_never_install_examples_into_an_existing_library(tmp_path: Path) -> None:
    app = ReleaseLauncher(tmp_path)
    app.make_ready()
    library = tmp_path / "independent"
    library.mkdir()
    (library / "work").write_text("saved")
    response = app.launch(None, "--root", str(library), inherit_library=False)
    assert response.returncode == 0, response.stderr
    assert len(app.actions) == 1 and app.actions[0][0] == "launch"
    assert str(library) in app.actions[0]
    assert (library / "work").read_text() == "saved"
    assert not app.library.exists()


def test_examples_refuse_an_independent_saved_body_location(tmp_path: Path) -> None:
    app = ReleaseLauncher(tmp_path)
    app.make_ready()
    result = app.launch(None, "--saved-body-root", str(tmp_path / "unrelated"))
    assert result.returncode != 0
    assert "--root" in result.stderr
    assert not app.actions
    assert not app.library.exists()
