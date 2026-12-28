import json

from tuner.domains.result import validate_domain_proposal
from tuner.domains.verify import _check_delivery_discipline
from tests.tuner.test_domain_brief_and_verify import _proposal_artifact


def test_pd_delta_is_accepted_only_for_pd_hyperparam(tmp_path):
    proposal = _proposal_artifact()
    proposal["kind"] = "pd_parameter_delta"
    proposal["change"] = {
        "serving_flags": {},
        "env": {},
        "files": [],
        "pd_parameter_delta": {"MAX_NUM_SEQS_prefill": {"baseline": 8, "winner": 16}},
    }
    assert not validate_domain_proposal(proposal, path="proposal")
    (tmp_path / "proposal.json").write_text(json.dumps(proposal), encoding="utf-8")
    result = {"status": "completed", "proposals": ["proposal.json"]}
    brief = {
        "domain": "hyperparam",
        "resource_grant": {},
        "process": {"workspace_dir": str(tmp_path)},
        "baseline_reference": {"launch": {"multi_node": {"mechanism": "pd_disaggregated"}}},
    }
    errors = []
    _check_delivery_discipline(brief, result, errors=errors)
    assert not errors
    brief["baseline_reference"]["launch"]["multi_node"] = None
    _check_delivery_discipline(brief, result, errors=errors)
    assert errors


def test_pd_delta_rejects_unchanged_or_ambiguous_entries():
    proposal = _proposal_artifact()
    proposal["kind"] = "pd_parameter_delta"
    proposal["change"] = {
        "serving_flags": {},
        "env": {},
        "files": [],
        "pd_parameter_delta": {"P": {"baseline": 8, "winner": 8}},
    }
    assert validate_domain_proposal(proposal, path="proposal")
