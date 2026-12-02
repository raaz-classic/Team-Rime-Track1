import pytest

from reproducibility import (
    bootstrap_positions,
    part2_paired_bootstrap,
    select_part2_items,
    selection_order,
)


def test_appendix_a_worked_hash_example():
    # Rime PS Appendix A, seed 123, facts_and_names, replicate 1, n=10.
    assert bootstrap_positions(123, "facts_and_names", 1, 3, 10) == [0, 8, 1]


def test_selection_hash_is_stable_and_seed_is_canonical():
    ids = ["team_b/item_2", "team_a/item_1", "team_c/item_1"]
    assert selection_order(ids, 123, "part2_items_en") == selection_order(reversed(ids), "123", "part2_items_en")
    with pytest.raises(ValueError):
        selection_order(ids, "0123", "part2_items_en")
    with pytest.raises(ValueError, match="ASCII team_id/item_id"):
        selection_order(["team/非ASCII"], 123, "part2_items_en")


def test_part2_select_excludes_own_team_and_caps_at_25():
    rows = [{"item_id": f"team_{i}/id_{j}", "language": "hi"} for i in range(4) for j in range(10)]
    rows += [{"item_id": "team_own/own_1", "language": "hi"}]
    chosen = select_part2_items(rows, 123, "hi", exclude_team_id="team_own")
    assert len(chosen) == 25
    assert all(not x.startswith("team_own/") for x in chosen)


def test_paired_part2_bootstrap_uses_exact_replicates_and_endpoints():
    rows = []
    for lang in ("hi", "ta", "en"):
        for i in range(4):
            rows.append({"language": lang, "item_id": f"team/item_{i}",
                         "system_value": 0.8 + i / 100, "baseline_value": 0.5 + i / 100})
    result = part2_paired_bootstrap(rows, 123, "speaker_similarity")
    assert result["replicates"] == 1000
    assert result["ci_endpoint_zero_based_indices"] == [24, 974]
    assert result["point_difference_equal_language_mean"] == pytest.approx(0.3)
    assert result["ci_95"] == pytest.approx([0.3, 0.3])
    with pytest.raises(ValueError):
        part2_paired_bootstrap(rows, 123, "speaker_similarity", replicates=999)


def test_part2_bootstrap_requires_all_three_scored_languages():
    rows = [{"language": "en", "item_id": "team/item", "system_value": 0.9, "baseline_value": 0.8}]
    with pytest.raises(ValueError, match="hi, ta, and en"):
        part2_paired_bootstrap(rows, 1, "intelligibility")
