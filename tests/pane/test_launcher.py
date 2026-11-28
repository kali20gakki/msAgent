"""Starting a run: which command, which interpreter, and where the logs go."""

from __future__ import annotations

import os
from pathlib import Path

from bridge.launcher import (
    STDERR_LOG,
    LaunchSpec,
    build_env,
    environment_problems,
    preflight,
    log_dir_for,
    read_dotenv,
    resolve_python,
    resolve_repo,
    running_python,
)


def spec_of(tmp_path: Path, **overrides) -> LaunchSpec:
    repo = tmp_path / "checkout"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "run.py").write_text("")
    (repo / "e2e_config.yaml").write_text("tuning: {}\n")

    python = repo / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")

    fields = {
        "repo_root": repo,
        "python": python,
        "run_dir": repo / "artifacts" / "tuner-test-1",
        "model": "Qwen3-30B-A3B",
    }
    fields.update(overrides)

    return LaunchSpec(**fields)  # type: ignore[arg-type]


def test_the_command_is_the_one_a_person_would_type(tmp_path: Path) -> None:
    spec = spec_of(tmp_path, config="e2e_config.yaml", extra_args=["--agent-max-turns", "250", "--goal", "8"])
    argv = spec.argv()

    assert argv[0] == str(spec.python)
    assert argv[1] == str(spec.repo_root / "src" / "run.py")
    assert argv[2:4] == ["tuner", "run"]
    assert argv[argv.index("--run-dir") + 1] == str(spec.run_dir)
    assert argv[argv.index("--config") + 1] == "e2e_config.yaml"
    # Every other flag is the run's own and reaches it as it was typed, in order
    # and at the end: the plugin keeps no second list of what it will pass on.
    assert argv[-4:] == ["--agent-max-turns", "250", "--goal", "8"]


def test_the_command_omits_what_was_not_asked_for(tmp_path: Path) -> None:
    spec = spec_of(tmp_path, config="")
    argv = spec.argv()

    assert "--config" not in argv
    # Nothing typed, nothing added: the plugin declares no flag of its own.
    assert argv == [
        str(spec.python),
        str(spec.repo_root / "src" / "run.py"),
        "tuner",
        "run",
        "--model",
        spec.model,
        "--run-dir",
        str(spec.run_dir),
        "--json",
    ]


def test_the_logs_sit_beside_the_run_so_an_empty_run_directory_stays_empty(tmp_path: Path) -> None:
    spec = spec_of(tmp_path)

    assert spec.log_dir == spec.run_dir.with_name(f"{spec.run_dir.name}.plugin")
    assert not spec.run_dir.exists(), "the run directory is the run's to create"


def test_a_run_directory_that_already_holds_something_is_refused(tmp_path: Path) -> None:
    spec = spec_of(tmp_path)
    spec.run_dir.mkdir(parents=True)
    (spec.run_dir / "state").write_text("")

    problems = preflight(spec)

    assert any("is not empty" in problem for problem in problems)


def test_a_checkout_without_the_bootstrapper_is_refused_before_a_process_exists(tmp_path: Path) -> None:
    spec = spec_of(tmp_path)

    (spec.repo_root / "src" / "run.py").unlink()

    problems = preflight(spec)

    assert any("src/run.py" in problem for problem in problems)


def test_a_config_that_is_not_there_is_refused_before_a_process_exists(tmp_path: Path) -> None:
    spec = spec_of(tmp_path, config="missing.yaml")

    problems = preflight(spec)

    assert any("missing.yaml" in problem for problem in problems)


def test_a_relative_config_is_looked_up_in_the_checkout(tmp_path: Path) -> None:
    spec = spec_of(tmp_path, config="e2e_config.yaml")

    assert preflight(spec) == []


def test_the_tools_a_run_needs_are_checked_on_the_path_it_would_inherit(tmp_path: Path, monkeypatch) -> None:
    # A session without the toolchain on its PATH: what a laptop looks like.
    # The run inherits the shell's PATH, so that is the one checked.
    monkeypatch.setenv("PATH", str(tmp_path / "not-there"))
    spec = spec_of(tmp_path)

    problems = environment_problems(spec)

    assert len(problems) == 1
    assert "vllm" in problems[0]
    assert "PATH" in problems[0]

    bin_dir = tmp_path / "toolchain" / "bin"
    bin_dir.mkdir(parents=True)
    for tool in ("vllm", "npu-smi", "ais_bench"):
        (bin_dir / tool).write_text("#!/bin/sh\n")
        (bin_dir / tool).chmod(0o755)

    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}/usr/bin")

    assert environment_problems(spec) == []


def test_the_runs_temp_files_live_with_the_checkout(tmp_path: Path, monkeypatch) -> None:
    """The run's temp files live under the checkout's own artifacts."""
    for name in ("TMPDIR", "TMP", "TEMP"):
        monkeypatch.delenv(name, raising=False)

    env = build_env(tmp_path)

    expected = str(tmp_path / "artifacts" / "local-temp")

    assert env["TMPDIR"] == expected
    assert env["TMP"] == expected
    assert env["TEMP"] == expected
    assert Path(expected).is_dir()


def test_a_deep_checkout_keeps_its_temp_files_with_it_too(tmp_path: Path, monkeypatch) -> None:
    """No detour to /tmp, however deep the checkout sits: the run stays in it."""
    for name in ("TMPDIR", "TMP", "TEMP"):
        monkeypatch.delenv(name, raising=False)

    deep = tmp_path / ("x" * 80)
    env = build_env(deep)

    assert env["TMPDIR"] == str(deep / "artifacts" / "local-temp")
    assert Path(env["TMPDIR"]).is_dir()


def test_an_absolute_config_is_looked_up_where_it_says(tmp_path: Path) -> None:
    config = tmp_path / "elsewhere" / "e2e.yaml"
    config.parent.mkdir()
    config.write_text("tuning: {}\n")
    spec = spec_of(tmp_path, config=str(config))

    assert preflight(spec) == []


def test_an_interpreter_that_is_not_there_is_named(tmp_path: Path) -> None:
    spec = spec_of(tmp_path)
    spec.python.unlink()

    assert any("interpreter" in problem for problem in preflight(spec))


def test_the_checkout_is_found_upward_from_the_session(tmp_path: Path) -> None:
    spec = spec_of(tmp_path)
    inside = spec.repo_root / "artifacts" / "deep"
    inside.mkdir(parents=True)

    assert resolve_repo("", inside) == spec.repo_root
    assert resolve_repo("", tmp_path / "elsewhere") is None
    assert resolve_repo(str(spec.repo_root), tmp_path) == spec.repo_root


def test_the_interpreter_is_the_setting_or_the_checkouts_venv(tmp_path: Path) -> None:
    spec = spec_of(tmp_path)
    elsewhere = tmp_path / "elsewhere" / "python"
    elsewhere.parent.mkdir()
    elsewhere.write_text("")

    assert resolve_python(spec.repo_root) == spec.python
    assert resolve_python(spec.repo_root, str(elsewhere)) == elsewhere

    # A setting that points at nothing falls back to the checkout's own venv
    # rather than failing every watch; preflight still checks what it picked.
    assert resolve_python(spec.repo_root, str(tmp_path / "nope")) == spec.python


def test_no_setting_and_no_repo_venv_falls_back_to_the_bridge_itself(tmp_path: Path) -> None:
    # `python3` on the PATH is the container's system python whenever the venv
    # was not activated in the shell that opened the session -- the run then
    # spawns the role agents with the wrong interpreter and dies on an import
    # the venv would have satisfied. "This one" is the bridge's own.
    repo = tmp_path / "bare"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "run.py").write_text("")

    assert resolve_python(repo) == running_python()


def test_a_dotenv_keeps_only_whole_key_value_lines(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text('ANTHROPIC_BASE_URL=https://example\n# a comment\nCLAUDE_CODE_X="quoted"\nhalf a line\n')

    assert read_dotenv(path) == {"ANTHROPIC_BASE_URL": "https://example", "CLAUDE_CODE_X": "quoted"}
    assert read_dotenv(tmp_path / "missing") == {}


def test_the_log_directory_is_the_one_the_events_name(tmp_path: Path) -> None:
    spec = spec_of(tmp_path)

    assert log_dir_for(spec.run_dir).name.endswith(".plugin")
    assert os.fspath(log_dir_for(spec.run_dir) / STDERR_LOG).endswith(f".plugin/{STDERR_LOG}")


def test_a_resume_is_the_command_a_person_would_type(tmp_path: Path) -> None:
    spec = spec_of(tmp_path, verb="resume", model="", config="")
    spec.run_dir.mkdir(parents=True)
    argv = spec.argv()

    assert argv[0] == str(spec.python)
    assert argv[1] == str(spec.repo_root / "src" / "run.py")
    # `tuner resume <run-dir>`: the run directory is the positional argument, and
    # neither a model nor a config belongs on the line -- both were settled when
    # the run was first recorded.
    assert argv[2:] == ["tuner", "resume", str(spec.run_dir), "--json"]
    assert "--model" not in argv
    assert "--config" not in argv


def test_a_resume_hands_the_flags_it_was_typed(tmp_path: Path) -> None:
    spec = spec_of(tmp_path, verb="resume", model="", config="", extra_args=["--unblock"])
    spec.run_dir.mkdir(parents=True)

    assert spec.argv()[-1] == "--unblock"


def test_a_resume_needs_the_run_it_continues_not_an_empty_directory(tmp_path: Path) -> None:
    spec = spec_of(tmp_path, verb="resume", model="", config="")

    problems = preflight(spec)

    assert any("is not a run directory" in problem for problem in problems)

    # The same directory that a new run would refuse -- a full one -- is exactly
    # the one a resume is for.
    spec.run_dir.mkdir(parents=True)
    (spec.run_dir / "state").mkdir()

    assert preflight(spec) == []


def test_a_resume_does_not_ask_for_the_e2e_config(tmp_path: Path) -> None:
    # A resumed run reads the config it recorded for itself, so a config that is
    # not on disk any more is no reason to refuse the resume.
    spec = spec_of(tmp_path, verb="resume", model="", config="missing.yaml")
    spec.run_dir.mkdir(parents=True)

    assert preflight(spec) == []
