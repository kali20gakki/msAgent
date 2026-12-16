import json

import pytest

from domain_agents.optix.trial import search_trial_limit


@pytest.mark.parametrize(("options", "expected"), [
    ({}, 20),
    ({"search_trials": None}, 20),
    ({"search_trials": 6}, 6),
])
def test_search_budget_reads_frozen_recipe(tmp_path, options, expected):
    recipe = tmp_path / "resolved.json"
    recipe.write_text(json.dumps({"optix": options}), encoding="utf-8")
    brief = {
        "process": {"read_only_paths": [str(recipe)]},
        "baseline_reference": {"launch": {"recipe_ref": str(recipe)}},
    }
    assert search_trial_limit(brief) == expected
