"""Real AISBench boundary for PD trials, always addressed through the router."""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from domain_agents.optix.benchmark_spec import perf_args


SCRIPTS = Path(__file__).parents[1] / "common/skills/tuner/aisbench-model-benchmark/scripts"


def run(argv, directory, timeout, *, env=None):
    """Bound the whole benchmark process tree, including activated environments."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "command.log").open("a", encoding="utf-8") as log:
        log.write(json.dumps(argv, ensure_ascii=False) + "\n")
        log.flush()
        process = subprocess.Popen(argv, stdout=log, stderr=log, env=env, start_new_session=os.name != "nt")
        try:
            code = process.wait(timeout=timeout)
            if code:
                raise ValueError(f"AISBench command failed ({code}); see {directory / 'command.log'}")
        finally:
            # Linux descendants may survive even when their immediate parent exits.
            if os.name != "nt":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            elif process.poll() is None:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            process.wait()


class AISBench:
    def __init__(self, context):
        self.context = context

    def _execute(self, plan, directory, timeout, mode, extra):
        endpoint = plan["endpoint"]
        settings = self.context["recipe"]["aisbench_args"]
        env = dict(os.environ)
        directory.mkdir(parents=True, exist_ok=False)
        argv = [sys.executable, str(SCRIPTS / "gen_aisbench_cmd.py"), "--exec", "--mode", mode,
                "--host", endpoint["host"], "--port", str(endpoint["port"]),
                "--model-name", endpoint["model"], "--model-path", settings["model_path"],
                "--work-dir", str(directory), *extra]
        if settings.get("env_cmd"):
            argv += ["--env-cmd", settings["env_cmd"]]
        # Honor the configured AISBench Python even if its bin directory is not
        # on PATH. The generator itself runs in Tuner's known Python environment.
        elif settings.get("python"):
            env["PATH"] = str(Path(settings["python"]).parent) + os.pathsep + env.get("PATH", "")
        started = time.monotonic()
        check = [settings.get("python") or ("python" if settings.get("env_cmd") else sys.executable), "-c",
                 "import importlib.metadata as m,sys; "
                 "actual=m.version('ais-bench-benchmark'); "
                 "sys.exit(0 if actual == sys.argv[1] else 'AISBench version mismatch: '+actual)",
                 self.context["benchmark_spec"]["tool_version"]]
        if settings.get("env_cmd"):
            check = ["bash", "-lc", settings["env_cmd"] + " && " + shlex.join(check)]
        run(check, directory, min(timeout, 60), env=env)
        timeout -= time.monotonic() - started
        if timeout <= 0:
            raise ValueError("benchmark budget exhausted during version check")
        run(argv, directory, timeout, env=env)
        produced = sorted(p for p in directory.iterdir() if p.is_dir() and
                          (p / ("performances" if mode == "perf" else "predictions")).is_dir())
        if len(produced) != 1:
            raise ValueError("AISBench must produce exactly one fresh measurement directory")
        if mode == "perf":
            root = produced[0] / "performances"
            metrics = [p for p in root.glob("*/*.json") if not p.name.endswith("_details.json")]
            if len(metrics) != 1 or len(list(root.glob("*/*.csv"))) != 1:
                raise ValueError("AISBench must produce one workload's metrics and latency distribution")
        return produced[0]

    def perf(self, plan, directory, timeout):
        # Revalidate the frozen file at each trial, rather than trusting mutable
        # context copies or accepting workload overrides from the candidate.
        ref = self.context["benchmark_spec"]["spec_file"]
        raw = Path(ref["path"]).read_bytes()
        brief = {"measurement_protocol": {"bench_protocol": self.context["benchmark_spec"]},
                 "workload": {"isl": self.context["spec"]["perf"]["input_tokens"],
                              "osl": self.context["spec"]["perf"]["output_tokens"],
                              "conc": self.context["spec"]["perf"]["concurrency"]}}
        args = perf_args(brief, raw)
        # Receipt snapshots have already created the parent directory.
        started = time.monotonic()
        produced = self._execute(plan, directory / "raw", timeout, "perf", args)
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise ValueError("measurement deadline reached before normalization")
        run([sys.executable, str(SCRIPTS / "parse_aisbench_result.py"), "--run-dir", str(produced),
             "--output", str(directory / "normalized.json")], directory, min(remaining, 60))
        return json.loads((directory / "normalized.json").read_text(encoding="utf-8"))

    def golden(self, plan, directory, timeout):
        from tuner.domains.bench_spec import sha256_of

        golden = self.context["spec"]["golden"]
        dataset = golden["dataset"]
        if sha256_of(Path(dataset["path"])) != dataset["sha256"]:
            raise ValueError("golden dataset sha256 mismatch")
        extra = ["--custom-dataset-path", dataset["path"]]
        for name, flag in (("max_out_tokens", "max-out-len"), ("batch", "batch-size"),
                           ("request_rate", "request-rate"), ("model_task", "model-task"),
                           ("temperature", "temperature"), ("seed", "seed")):
            extra += ["--" + flag, str(golden[name])]
        produced = self._execute(plan, directory / "raw", timeout, "golden", extra)
        paths = sorted(set(produced.glob("predictions/*/*.json")) | set(produced.glob("predictions/*/*.jsonl")))
        if len(paths) != 1:
            raise ValueError("golden must produce exactly one prediction set")
        spec = importlib.util.spec_from_file_location("optix_pd_predictions", SCRIPTS / "compare_aisbench_predictions.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        predictions = module.load_predictions(paths[0])
        # Missing outputs must fail even if both sides happen to lose the same row.
        with Path(dataset["path"]).open(encoding="utf-8") as stream:
            expected = sum(1 for line in stream if line.strip())
        if len(predictions) != expected or any(not isinstance(p, str) or not p for p in predictions):
            raise ValueError("golden outputs are missing or unextractable")
        return predictions
