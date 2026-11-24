"""Starting a run: which command, which interpreter, and where the logs go."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from bridge.launcher import (
    STDERR_LOG,
    LaunchSpec,
    build_env,
    environment_problems,
    preflight,
    log_dir_for,
    read_dotenv,
    recorded_service_groups,
    resolve_python,
    resolve_repo,
    running_python,
    stop_recorded_services,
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
    spec = spec_of(tmp_path, config="e2e_config.yaml", max_turns="250", goal="8")
    argv = spec.argv()

    assert argv[0] == str(spec.python)
    assert argv[1] == str(spec.repo_root / "src" / "run.py")
    assert argv[2:4] == ["tuner", "run"]
    assert argv[argv.index("--run-dir") + 1] == str(spec.run_dir)
    assert argv[argv.index("--config") + 1] == "e2e_config.yaml"
    assert argv[argv.index("--agent-max-turns") + 1] == "250"
    # The declared target reaches the run as its own flag, unchanged: the run
    # owns what a goal means, the plugin only carries what a person typed.
    assert argv[argv.index("--goal") + 1] == "8"


def test_the_command_omits_what_was_not_asked_for(tmp_path: Path) -> None:
    spec = spec_of(tmp_path, config="")
    argv = spec.argv()

    assert "--config" not in argv
    assert "--agent-max-turns" not in argv
    # No goal typed, none passed: the run keeps its own default, and the pane
    # shows whichever goal that produced.
    assert "--goal" not in argv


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


def test_a_dataset_is_passed_the_way_the_preflight_gate_reads_it(tmp_path: Path) -> None:
    dataset = tmp_path / "golden.jsonl"
    dataset.write_text('{"question": "q", "answer": "a"}\n')
    spec = spec_of(tmp_path, dataset=str(dataset))
    argv = spec.argv()

    # PF-8 reads the golden dataset from the CLI; the yaml key does not feed it
    assert argv[argv.index("--dataset") + 1] == str(dataset)
    assert preflight(spec) == []


def test_a_dataset_that_is_not_there_is_refused_before_a_process_exists(tmp_path: Path) -> None:
    spec = spec_of(tmp_path, dataset="missing.jsonl")

    problems = preflight(spec)

    assert any("missing.jsonl" in problem and "PF-8" in problem for problem in problems)


def test_a_dataset_that_is_not_asked_for_is_not_passed(tmp_path: Path) -> None:
    spec = spec_of(tmp_path)

    assert "--dataset" not in spec.argv()
    assert preflight(spec) == []


def test_the_tools_a_run_needs_are_checked_on_the_path_it_would_inherit(tmp_path: Path, monkeypatch) -> None:
    # A session without the toolchain on its PATH: what a laptop looks like
    monkeypatch.setenv("PATH", str(tmp_path / "not-there"))
    spec = spec_of(tmp_path)

    problems = environment_problems(spec)

    assert len(problems) == 1
    assert "vllm" in problems[0]
    assert "pathPrefix" in problems[0]

    bin_dir = tmp_path / "toolchain" / "bin"
    bin_dir.mkdir(parents=True)
    for tool in ("vllm", "npu-smi", "ais_bench"):
        (bin_dir / tool).write_text("#!/bin/sh\n")
        (bin_dir / tool).chmod(0o755)

    spec.path_prefix = [str(bin_dir)]

    assert environment_problems(spec) == []


def test_the_path_prefixes_go_in_front_of_the_run_path(tmp_path: Path, monkeypatch) -> None:
    first = tmp_path / "one" / "bin"
    second = tmp_path / "two" / "bin"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    monkeypatch.setenv("PATH", "/usr/bin")

    env = build_env(tmp_path, [str(first), str(second)])

    assert env["PATH"] == f"{first}{os.pathsep}{second}{os.pathsep}/usr/bin"


def test_an_environment_without_prefixes_leaves_the_path_alone(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PATH", "/usr/bin")

    assert build_env(tmp_path, [])["PATH"] == "/usr/bin"


def test_a_shallow_repo_keeps_its_temp_files_with_it(monkeypatch) -> None:
    """The run's temp files live under the checkout's own artifacts."""
    for name in ("TMPDIR", "TMP", "TEMP"):
        monkeypatch.delenv(name, raising=False)

    # A genuinely short root: pytest's own tmp_path (and tempfile's default
    # beneath it) sits deeper than the socket cap's margin on some machines,
    # and this test is about a checkout that fits, not about where the test
    # runner happens to keep its files.
    shallow = Path(tempfile.mkdtemp(prefix="msagent-shallow-", dir="/tmp"))

    try:
        env = build_env(shallow, [])

        expected = str(shallow / "artifacts" / "local-temp")

        assert env["TMPDIR"] == expected
        assert env["TMP"] == expected
        assert env["TEMP"] == expected
        assert Path(expected).is_dir()
    finally:
        shutil.rmtree(shallow, ignore_errors=True)


def test_a_repo_nested_too_deep_falls_back_to_a_short_temp_dir(tmp_path: Path, monkeypatch) -> None:
    """A deep checkout would push vLLM's socket paths past the Unix cap.

    vLLM binds its ZMQ sockets as `<TMPDIR>/<uuid>`, and a Unix socket path is
    capped at 107 characters: a repo under this plugin's own bundled copy is
    deep enough to hit it, and the serve it starts dies on startup. The temp
    dir moves to a short /tmp path instead, named per repo so one checkout's
    temp files are not another's.
    """
    for name in ("TMPDIR", "TMP", "TEMP"):
        monkeypatch.delenv(name, raising=False)

    deep = tmp_path / ("x" * 80)
    env = build_env(deep, [])

    assert len(env["TMPDIR"]) <= 40
    assert env["TMPDIR"].startswith("/tmp/msagent-")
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


def _write_service_start(run_dir: Path, pid: int, pgid: int) -> None:
    """One task_done for a service.start, the way the event log records a serve."""
    events = run_dir / "events"
    events.mkdir(parents=True, exist_ok=True)
    record = {
        "seq": 1,
        "type": "task_done",
        "payload": {
            "task_id": "r001-service.start-0001",
            "kind": "service.start",
            "status": "succeeded",
            "metrics": {"pid": pid, "pgid": pgid, "port": 8007, "reused": False},
        },
    }
    with (events / "events.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(record) + "\n")


def test_the_services_a_run_recorded_are_read_from_its_own_log(tmp_path: Path) -> None:
    spec = spec_of(tmp_path)

    assert recorded_service_groups(spec.run_dir) == []

    _write_service_start(spec.run_dir, pid=101, pgid=101)
    _write_service_start(spec.run_dir, pid=102, pgid=102)

    assert recorded_service_groups(spec.run_dir) == [101, 102]


def test_a_stopped_run_takes_its_recorded_services_with_it(tmp_path: Path) -> None:
    spec = spec_of(tmp_path)
    left_behind = subprocess.Popen(
        ["sleep", "300"],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    gone = subprocess.Popen(
        ["sleep", "0"],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    gone.wait()
    _write_service_start(spec.run_dir, pid=left_behind.pid, pgid=left_behind.pid)
    _write_service_start(spec.run_dir, pid=gone.pid, pgid=gone.pid)

    stopped = stop_recorded_services(spec.run_dir)

    assert left_behind.pid in stopped
    assert gone.pid not in stopped, "a process that already ended is not named as stopped"
    assert left_behind.wait(timeout=10) is not None


def test_a_run_without_events_leaves_everything_untouched(tmp_path: Path) -> None:
    spec = spec_of(tmp_path)
    spec.run_dir.mkdir(parents=True)

    assert stop_recorded_services(spec.run_dir) == []
    assert recorded_service_groups(spec.run_dir) == []
