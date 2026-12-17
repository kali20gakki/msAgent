"""State machine spec: states, transitions, file naming and draft templates.

新增一条强制动作只需要：在本文件模板加字段 + schemas/validators 加校验，
零隐藏副作用（设计文档 §6.3）。
"""

from __future__ import annotations

import re
from typing import Any

SCHEMA_VERSION = "kernel-state/v1"

STATES = ("setup", "plan", "implement", "verify", "deliver", "aborted")
TERMINAL = ("deliver", "aborted")

TRANSITIONS: dict[str, tuple[str, ...]] = {
    "setup": ("plan", "aborted"),
    "plan": ("implement", "verify", "deliver", "aborted"),
    "implement": ("verify", "plan", "deliver", "aborted"),
    "verify": ("plan", "deliver", "aborted"),
    "deliver": (),
    "aborted": (),
}

# ---------------------------------------------------------------- 文件名规则

_FILE_RE = re.compile(r"^(setup|deliver|aborted)\.json$|^r(\d{2,})_(plan|implement|verify)\.json$")


def state_filename(state: str, round_no: int) -> str:
    if state in ("setup", "deliver", "aborted"):
        return f"{state}.json"
    return f"r{round_no:02d}_{state}.json"


def parse_filename(name: str) -> tuple[str, int] | None:
    match = _FILE_RE.match(name)
    if not match:
        return None
    if match.group(1):
        return match.group(1), 0
    return match.group(3), int(match.group(2))


# ---------------------------------------------------------------- 草稿模板
# None/""/[] 均为待填占位：schemas 校验会逐字段拒收并给出修法。

def draft_template(state: str) -> dict[str, Any]:
    """各状态 thinking/results/decision 的空白骨架（meta 由 engine 生成）。"""
    templates: dict[str, dict[str, Any]] = {
        "setup": {
            "thinking": {
                "objective_understanding": "",
                "environment_assessment": "",
                "baseline_strategy_rationale": "",
            },
            "results": {
                "brief_verified": None,
                "isolated_source_root": "",
                "tracked_source_package": "",
                "original_fingerprint": "",
                "baseline_source_mode": None,
                "baseline_metrics": {
                    "throughput_qps_median": None,
                    "throughput_samples": [],
                    "ttft_ms_median": None,
                    "tpot_ms_median": None,
                    "noise_band_pct": None,
                },
                "evidence_refs": [],
            },
            "decision": {"next_state": "plan", "handoff_notes": ""},
        },
        "plan": {
            "thinking": {
                "profile_diagnosis": {
                    "summary": "",
                    "prefill_vs_decode_insight": "",
                    "profile_decision": None,
                    "profile_decision_basis": "",
                },
                "exploration_sources": [],
                "opportunities": [],
                "selection_tradeoff": "",
            },
            "results": {
                "profiled_fingerprint": "",
                "profiling_source": None,
                "coverage": {"nodes_profiled": [], "ranks_profiled": [], "coverage_complete": None},
                "bottleneck_breakdown": {
                    "compute_pct": None,
                    "communication_pct": None,
                    "memory_copy_pct": None,
                    "host_scheduling_pct": None,
                    "other_pct": None,
                },
                "top_hotspots": [],
                "verification_plan": {
                    "local_accuracy_plan": "",
                    "local_perf_criterion": "",
                    "planned_e2e_mode": None,
                    "e2e_accept_criterion": "",
                },
                "service_disposition": None,
                "release_receipt_ref": None,
                "evidence_refs": [],
            },
            "decision": {
                "next_state": None,
                "selected_opportunity_id": None,
                "stop_reason": None,
                "handoff_notes": "",
            },
        },
        "implement": {
            "thinking": {
                "opportunity_id": "",
                "implementation_design": "",
                "iterations_and_dead_ends": [],
                "local_result_analysis": "",
            },
            "results": {
                "base_fingerprint": "",
                "candidate_fingerprint": "",
                "modified_files": [],
                "diff_ref": "",
                "effective_load_check": {"verified": None, "no_fallback": None, "evidence_ref": ""},
                "local_accuracy": {
                    "passed": None,
                    "cases_total": None,
                    "cases_passed": None,
                    "max_abs_error": None,
                    "reference_description": "",
                    "evidence_ref": "",
                },
                "local_performance": {
                    "measured": None,
                    "baseline_us": None,
                    "candidate_us": None,
                    "speedup": None,
                    "evidence_ref": "",
                },
            },
            "decision": {
                "next_state": None,
                "outcome": None,
                "defer_e2e_rationale": None,
                "rollback_verified": None,
                "handoff_notes": "",
            },
        },
        "verify": {
            "thinking": {
                "verified_opportunity_ids": [],
                "estimated_vs_actual_review": "",
                "tradeoff_and_adoption_reasoning": "",
                "next_step_reasoning": "",
            },
            "results": {
                "verified_rounds_covered": [],
                "measured_fingerprint": "",
                "runtime_source_binding_ref": "",
                "service_stability": {
                    "healthy": None,
                    "integration_smoke_passed": None,
                    "e2e_accuracy_tested": None,
                    "accuracy_disclosure": "",
                    "deploy_wait_s": None,
                    "precheck_ref": "",
                },
                "metrics": {
                    "throughput_samples": [],
                    "throughput_qps_median": None,
                    "ttft_ms_median": None,
                    "tpot_ms_median": None,
                    "delta_vs_original_pct": None,
                    "delta_vs_prev_verified_best_pct": None,
                    "ttft_delta_vs_prev_verified_best_pct": None,
                    "tpot_delta_vs_prev_verified_best_pct": None,
                },
                "slo_check": {"passed": None, "violations": []},
                "post_decision_state": {
                    "effective_fingerprint": "",
                    "state_verified": None,
                    "evidence_ref": "",
                },
                "evidence_refs": [],
            },
            "decision": {
                "round_outcome": None,
                "next_state": None,
                "stop_reason": None,
                "handoff_notes": "",
            },
        },
        "deliver": {
            "thinking": {
                "executive_summary": "",
                "remaining_opportunities_for_other_domains": "",
                "limitations_and_disclosures": [],
            },
            "results": {
                "cleanup": {
                    "services_released": None,
                    "background_processes_stopped": None,
                    "evidence_ref": "",
                },
                "final_fingerprint": "",
                "final_e2e_verify_ref": None,
                "has_retained_changes": None,
                "delivered_files": [],
                "kernel_result_ref": "kernel_result.json",
                "proposal_ref": None,
                "final_report_ref": "",
                "final_e2e_delta_vs_original_pct": None,
            },
            "decision": {"domain_status": None, "stop_reason": None},
        },
        "aborted": {
            "thinking": {"root_cause": ""},
            "results": {
                "cleanup": {
                    "services_released": None,
                    "background_processes_stopped": None,
                    "evidence_ref": "",
                },
                "rollback_to_verified_best": None,
                "evidence_refs": [],
                "kernel_result_ref": "kernel_result.json",
            },
            "decision": {"domain_status": None},
        },
    }
    return templates[state]
