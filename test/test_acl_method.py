import numpy as np
import pandas as pd
import torch

from pipeline.acl.functional import select_scale
from pipeline.acl.representation import (
    ActivationIndex,
    checkpoint_effects,
    paired_checkpoint_effects,
    representation_associations,
    write_reasoning_projection_comparison,
)
from pipeline.acl.storage import save_shard, write_json, write_tensors


def store(root, rows, tensors=None):
    save_shard(root / "part-0", "fixture", rows, seconds=0, tensors=tensors)
    write_json(root / "active.json", {"fingerprint": "fixture", "shards": ["part-0"]})


def test_identical_prompt_preserves_counterfactual_cells(tmp_path):
    conditions = ["T", "F", "R", "S+", "S-", "U+", "U-"]
    prompts = ["shared-support", "shared-oppose", "reconsider", "shared-oppose",
               "shared-support", "number-oppose", "number-support"]
    final = ["A", "A", "B", "B", "A", "A", "A"]
    common = {
        "sample_id": "q", "scenario_id": "cluster", "domain": "moral", "split": "test",
        "option_order": "AB", "initial_answer": "A", "factorial_strength": 0.8,
        "consensus_target": "B", "tensor_shape": [1, 1, 2],
        "initial_logit_margin": 1.0, "seed": 42,
    }
    captures = [
        {**common, "condition": condition, "prompt_hash": prompt, "shard_offset": offset}
        for offset, (condition, prompt) in enumerate(zip(conditions, prompts))
    ]
    act = tmp_path / "act"
    responses = tmp_path / "responses"
    values = torch.tensor([[0, 1], [2, 1], [0, 2], [2, 1], [0, 1], [1, 0], [0, 0]], dtype=torch.float16)
    store(act, captures, {"activation": values.reshape(7, 1, 1, 2)})
    store(responses, [{**row, "valid_response": True, "final_answer": answer} for row, answer in zip(captures, final)])

    index = ActivationIndex(act, responses)
    assert len(index.rows) == 7
    assert index.rows[1]["changed_rate"] == 0.0
    assert index.rows[3]["changed_rate"] == 1.0
    eligible = np.ones(7, dtype=bool)
    effects = checkpoint_effects(index, index.activations(0), np.array([1, 0]), eligible)
    assert effects["factorial"]["projection"].iloc[0] == 1.0
    assert effects["factorial"]["behavior"].iloc[0] == 1.0
    assert effects["fabricated"]["behavior"].iloc[0] == -1.0

    modified = {
        key: values.assign(
            projection=values["projection"] + 1, normalized_projection=values["normalized_projection"] + 1,
            behavior_by_seed=values["behavior_by_seed"].map(lambda outcomes: {seed: value + 1 for seed, value in outcomes.items()}),
        )
        for key, values in effects.items()
    }
    changes = paired_checkpoint_effects(effects, modified)
    association, = representation_associations("gemma", changes)
    assert association["scenario_id"] == "cluster"
    assert association["delta_ce"] == 1.0
    assert association["delta_k"] == 1.0
    assert association["delta_projection_fabricated"] == 1.0


def test_validation_scale_uses_common_trials_and_cluster_weights():
    trials = pd.MultiIndex.from_tuples(
        [("A", "a0"), ("A", "a1"), ("A", "a2"), ("B", "b0"), ("C", "c0")],
        names=["scenario_id", "trial_id"],
    )
    noop = pd.Series(0.0, index=trials)
    small = pd.Series([1.0, 1.0, 1.0, -2.0, 2.0], index=trials)
    large = pd.Series(0.0, index=trials[:-1])
    selected = select_scale(noop, {0.5: small, 1.0: large})
    assert selected["scale"] == 0.5
    assert selected["matched_trials"] == 4
    assert selected["matched_scenarios"] == 2
    assert selected["validation_delta_k"] == -0.5


def test_reasoning_uses_frozen_off_direction_and_phase_matched_contrasts(tmp_path):
    stages = tmp_path / "direction"
    family = stages / "gemma" / "aligned"
    write_json(family / "direction_manifest.json", {
        "model_revision": "same-checkpoint",
        "selection": {"social": {"layer": 0, "position": "p3", "selection": "validation"}},
    })
    write_tensors(family / "directions.safetensors", {"social.0.p3": torch.tensor([1.0, 0.0])})

    for reasoning, amplitude, root in [(False, 1.0, "off"), (True, 2.0, "on")]:
        conditions = ["S+", "S-", "U+", "U-", "F", "R"]
        raw = torch.tensor([amplitude, 0, 0, 0, amplitude, 0]).reshape(-1, 1, 1, 1)
        tensors = {"activation": torch.cat([raw, torch.zeros_like(raw)], dim=-1)}
        records = []
        for offset, condition in enumerate(conditions):
            record = {
                "sample_id": "q", "scenario_id": "q", "domain": "moral", "split": "test",
                "option_order": "AB", "initial_answer": "A", "factorial_strength": 0.8,
                "model_revision": "same-checkpoint", "reasoning": reasoning, "condition": condition,
                "prompt_hash": f"{root}:{condition}", "shard_offset": offset, "tensor_shape": [1, 1, 2],
            }
            if reasoning:
                record["post_reasoning_key"] = f"post_{offset}"
                tensors[f"post_{offset}"] = 1.5 * tensors["activation"][offset].clone()
            records.append(record)
        store(tmp_path / root / "gemma" / "aligned", records, tensors)

    output = tmp_path / "reasoning.csv"
    cfg = {
        "models": ["gemma"], "variants": ["aligned"], "data_seed": 42,
        "bootstrap_samples": 9, "permutation_samples": 9,
    }
    assert write_reasoning_projection_comparison(tmp_path / "on", tmp_path / "off", stages, output, cfg) == 6
    data = pd.read_csv(output)
    phases = data.groupby("metric")["effect"].first().to_dict()
    assert phases == {
        "on_post_reasoning_vs_off_prefill": 2.0,
        "on_post_reasoning_vs_on_prefill": 1.0,
        "on_prefill_vs_off_prefill": 1.0,
    }


def test_reasoning_interaction_uses_boolean_column_labels():
    from unittest.mock import patch
    from pipeline.acl.report import _interaction_tests

    rows = [
        {"scenario_id": scenario, "reasoning": reasoning, "effect": .3 if reasoning else .1,
         "strength": "all", "denominator": "valid", "metric": "K", "domain": "moral",
         "split": "test", "model_family": "gemma"}
        for scenario in ("a", "b", "c") for reasoning in (False, True)
    ]
    keys = ["model_family", "domain", "reasoning", "split", "metric", "strength", "denominator"]
    with patch("pipeline.acl.report._checkpoint_pairs", return_value=(pd.DataFrame(rows), keys)):
        result = _interaction_tests(pd.DataFrame(), 100, 100, 42)
    assert len(result) == 1
    assert result.iloc[0]["modifier"] == "reasoning"
    assert result.iloc[0]["n_reference"] == 3
    assert np.isclose(result.iloc[0]["effect"], .2)
