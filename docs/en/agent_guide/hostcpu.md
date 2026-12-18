# HostCPU Host Performance Tuning

`HostCPU` is an agent for **host-side** (CPU/NUMA/interrupt/core binding) performance in Ascend NPU training and inference scenarios. It audits host configurations, works out CPU core binding plans, and runs attribution orchestration for host-side bottlenecks with unclear symptoms.

## 1. Agent Positioning

- Targets host-side configuration, core binding, and system-level interference issues, and divides responsibilities with NPU-side Profiling analysis.
- Performs read-only collection and plan output only. For write operations such as `taskset`, `sysctl`, and `cgroup`, it outputs only the commands by default and runs them only after you confirm.
- Applies to scenarios such as bringing up a new machine, switching containers, core binding not taking effect, low CPU utilization, and slower training.

## 2. Core Capabilities

- **Host Configuration Audit**: Collects eight domains, namely NUMA, core binding, huge pages, frequency, interrupts, cgroup, environment variables, and NPU adaptation. It outputs graded verdicts, combined diagnostics, a change list (command, rollback, and verification), and an HTML report based on thresholds and device model profiles.
- **Core Binding and NUMA Affinity Plans**: Divides core sets by rank, worker, and engine, and outputs `taskset`, `cpuset`, and OMP plans, along with rollback and verification scripts.
- **Symptom Attribution Orchestration**: Runs configuration review → attribution quantification → action ranking, and outputs a summary page and a machine-readable index.
- **Direct Handling of Narrow Requests**: When you need only a configuration check or a core binding plan, the agent calls the corresponding skill directly, without extra orchestration.

## 3. Recommended Usage

- State the specific scenario (configuration check, core binding plan, or slow training diagnosis) and the target process or NPU ID.
- If you need a plan that you can apply, state the execution form (takes effect at runtime or is injected at the next startup) and your current permissions.
- For write operations, the agent provides the command, rollback, and verification methods first and runs the command after you confirm.

## 4. Built-in Skills

| Skill | Purpose |
| --- | --- |
| `msagent-perf-cpu-config-audit` | Host configuration health check: single-point snapshot of the eight domains, graded verdicts, a change list, and an HTML report |
| `msagent-perf-cpu-bind-tune` | Core binding and NUMA affinity plan solving: core set division, plan, and rollback and verification scripts |
| `msagent-perf-cpu-perf-triage` | Orchestration entry point when symptoms are unclear: configuration review → attribution quantification → action ranking and summary page |

## 5. Boundaries

- NPU-side Profiling data analysis (`ascend_pt`, operator hot spots, communication bottlenecks, and MFU) → hand over to `Profiler`.
- Code or operator rewriting and NPU microarchitecture analysis are out of scope for this agent.
- Continuous time-series observation (throttling curves and frequency reduction trends) is limited to single-point snapshots and short-window collection.
