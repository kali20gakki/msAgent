"""Hyperparam port grant contract."""
from tuner.domains.brief import build_domain_brief
from tuner.domains.handoff import validate_domain_brief
from tests.tuner.test_domain_brief_and_verify import _sources


def test_only_hyperparam_defaults_to_all_ports_and_passes_schema():
    brief = build_domain_brief(_sources(slot="hyperparam"))
    assert brief["resource_grant"]["port_policy"] == "all"
    assert validate_domain_brief(brief, path="brief") == []
    other = build_domain_brief(_sources(slot="kernel"))
    assert "port_policy" not in other["resource_grant"]
    other["resource_grant"]["port_policy"] = "all"
    assert validate_domain_brief(other, path="brief")
    brief["resource_grant"]["port_policy"] = "unknown"
    assert validate_domain_brief(brief, path="brief")
