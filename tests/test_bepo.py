"""Focused unit tests for the public Gated-BEPO implementation."""

import numpy as np
import torch

from gigpo import core_bepo


class _Cfg(dict):
    pass


def _inputs(states_per_traj, rewards_per_traj, response_length=4):
    states, rewards, groups, trajectories, steps = [], [], [], [], []
    for trajectory, (traj_states, traj_rewards) in enumerate(
        zip(states_per_traj, rewards_per_traj)
    ):
        for step, (state, reward) in enumerate(zip(traj_states, traj_rewards)):
            states.append(state)
            rewards.append(float(reward))
            groups.append("group-0")
            trajectories.append(f"trajectory-{trajectory}")
            steps.append(step)
    batch_size = len(states)
    return {
        "anchor_obs": np.asarray(states, dtype=object),
        "rewards": np.asarray(rewards, dtype=object),
        "index": np.asarray(groups, dtype=object),
        "traj_index": np.asarray(trajectories, dtype=object),
        "step_idx": np.asarray(steps, dtype=object),
        "token_level_rewards": torch.zeros(batch_size, response_length),
        "eos_mask": torch.ones(batch_size, response_length),
    }


def _run(inputs, **overrides):
    cfg = _Cfg(
        gamma=0.9,
        use_gae=False,
        max_iter=100,
        tol=1e-9,
        init="zero",
        step_cost=0.0,
        combine_mode="step_only",
        normalize_step=False,
        clip_advantage=None,
        min_traj_per_uid=1,
        fallback="none",
        step_mode="fixed_point",
        gate_mode="none",
    )
    cfg["lambda"] = 0.0
    cfg.update(overrides)
    advantages, _, metrics = core_bepo.compute_bepo_advantage(
        token_level_rewards=inputs["token_level_rewards"],
        eos_mask=inputs["eos_mask"],
        anchor_obs=inputs["anchor_obs"],
        rewards=inputs["rewards"],
        index=inputs["index"],
        traj_index=inputs["traj_index"],
        step_idx=inputs["step_idx"],
        cfg=cfg,
        gigpo_mode="mean_norm",
    )
    return advantages[:, 0].numpy(), metrics


def test_self_loops_are_penalized_and_progress_is_rewarded():
    inputs = _inputs(
        [["A", "A", "A", "B"], ["A", "B"]],
        [[0, 0, 0, 1], [0, 1]],
    )
    advantages, _ = _run(inputs)
    assert np.all(advantages[[0, 1]] < 0)
    assert np.all(advantages[[2, 4]] > 0)


def test_row_reordering_does_not_change_advantages():
    inputs = _inputs(
        [["A", "B", "C", "A", "D"], ["A", "D"]],
        [[0, 0, 0, 0, 1], [0, 1]],
    )
    baseline, _ = _run(inputs)
    permutation = np.random.RandomState(0).permutation(len(baseline))
    shuffled = {
        name: value[permutation]
        for name, value in inputs.items()
    }
    reordered, _ = _run(shuffled)
    restored = np.empty_like(reordered)
    restored[permutation] = reordered
    np.testing.assert_allclose(restored, baseline, atol=1e-6)


def test_gate_requires_repeated_state_with_distinct_successors():
    step_state = {0: "S", 1: "G", 2: "S", 3: "F"}
    step_next = {
        0: "G",
        1: core_bepo.TERMINAL_STATE,
        2: "F",
        3: core_bepo.TERMINAL_STATE,
    }
    gate, branch_count = core_bepo.compute_state_gate(
        step_state,
        step_next,
        np.arange(4),
        min_state_count=2,
        min_successors=2,
    )
    assert gate[0] == gate[2] == 1.0
    assert gate[1] == gate[3] == 0.0
    assert branch_count == 1


def test_repeated_state_with_one_successor_is_not_gated():
    step_state = {0: "S", 1: "A", 2: "S", 3: "A"}
    step_next = {
        0: "A",
        1: core_bepo.TERMINAL_STATE,
        2: "A",
        3: core_bepo.TERMINAL_STATE,
    }
    gate, branch_count = core_bepo.compute_state_gate(
        step_state,
        step_next,
        np.arange(4),
        min_state_count=2,
        min_successors=2,
    )
    assert all(value == 0.0 for value in gate.values())
    assert branch_count == 0


def test_hard_gate_changes_branch_heavy_batch():
    inputs = _inputs(
        [["S", "G"], ["S", "F"]],
        [[0, 1], [0, 0]],
    )
    inputs["token_level_rewards"][:2, -1] = 1.0
    ungated, _ = _run(inputs, combine_mode="add", gate_mode="none")
    gated, metrics = _run(
        inputs,
        combine_mode="add",
        gate_mode="hard",
        eta_min=0.3,
        gate_min_state_count=2,
        gate_min_successors=2,
    )
    assert not np.allclose(gated, ungated)
    assert metrics["bepo/rho_one_ratio"] > 0.0


def test_invalid_edge_does_not_create_false_branch():
    step_state = {0: "A", 1: "B", 2: "A", 3: "A", 4: "B"}
    step_next = {
        0: "B",
        1: core_bepo.TERMINAL_STATE,
        2: "A",
        3: "B",
        4: core_bepo.TERMINAL_STATE,
    }
    valid = np.asarray([True, True, False, True, True])
    gate, branch_count = core_bepo.compute_state_gate(
        step_state,
        step_next,
        np.arange(5),
        min_state_count=2,
        min_successors=2,
        action_valid=valid,
    )
    assert all(value == 0.0 for value in gate.values())
    assert branch_count == 0


def test_terminal_outcomes_use_distinct_sentinels():
    assert core_bepo._terminal_sentinel("success") == core_bepo.TERMINAL_SUCCESS
    assert core_bepo._terminal_sentinel("failure") == core_bepo.TERMINAL_FAILURE
    assert core_bepo._terminal_sentinel("truncated") == core_bepo.TERMINAL_TRUNCATED
    assert core_bepo._terminal_sentinel(None) == core_bepo.TERMINAL_STATE


def test_invalid_gate_mode_is_rejected():
    inputs = _inputs([["A"]], [[0]])
    try:
        _run(inputs, gate_mode="soft")
    except ValueError as error:
        assert "gate_mode" in str(error)
    else:
        raise AssertionError("unsupported gate mode should fail")
