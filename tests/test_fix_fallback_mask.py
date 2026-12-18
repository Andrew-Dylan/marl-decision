"""Unit tests verifying empty-intersection action-mask fallback stays inside env_mask."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from marl_decision.algos.shield.projection import (
    apply_action_mask_and_projection,
    ordered_shield_project_logits,
)
from marl_decision.algos.stubs import (
    ensure_feasible_mask_np,
    ensure_feasible_mask_torch,
)


class TestFallbackMaskStaysInsideEnvMask(unittest.TestCase):
    def test_disjoint_env_allows_only_zero_across_modes_and_action_spaces(self) -> None:
        for n_actions in (7, 9):
            env_mask = torch.zeros((1, n_actions), dtype=torch.bool)
            env_mask[0, 0] = True
            disjoint_shield = ~env_mask
            raw_logits = torch.linspace(-1.0, 2.0, n_actions).unsqueeze(0)
            for use_ordered in (True, False):
                for pass_mode in ("shield_mask", "eff_mask_empty", "eff_mask_outside_env"):
                    with self.subTest(
                        n_actions=n_actions,
                        use_ordered=use_ordered,
                        pass_mode=pass_mode,
                    ):
                        kwargs: dict[str, torch.Tensor] = {}
                        if pass_mode == "shield_mask":
                            kwargs["shield_mask"] = disjoint_shield
                        elif pass_mode == "eff_mask_empty":
                            kwargs["eff_mask"] = torch.zeros_like(env_mask)
                        else:
                            outside = torch.zeros_like(env_mask)
                            outside[0, 4] = True
                            kwargs["eff_mask"] = outside

                        logits, raw_argmax, eff, env_masked = apply_action_mask_and_projection(
                            raw_logits,
                            use_action_mask=True,
                            use_ordered_projection=use_ordered,
                            env_mask=env_mask,
                            **kwargs,
                        )
                        self.assertEqual(int(raw_argmax.item()), 0)
                        self.assertEqual(int(logits.argmax(dim=-1).item()), 0)
                        self.assertFalse(bool((eff & ~env_mask).any()))
                        self.assertTrue(bool(eff[0, 0]))
                        self.assertEqual(int(eff.sum().item()), 1)
                        self.assertTrue(torch.isfinite(logits).all())
                        self.assertTrue(torch.isfinite(env_masked).all())

    def test_ordered_shield_project_logits_respects_env_mask(self) -> None:
        for n_actions in (7, 9):
            env_mask = torch.zeros((1, n_actions), dtype=torch.bool)
            env_mask[0, 0] = True
            env_masked_logits = torch.zeros((1, n_actions), dtype=torch.float32).masked_fill(
                ~env_mask, -1e9
            )
            outside = torch.zeros_like(env_mask)
            outside[0, 4] = True
            for eff_in in (torch.zeros_like(env_mask), outside):
                with self.subTest(n_actions=n_actions, eff_in_any=bool(eff_in.any())):
                    proj = ordered_shield_project_logits(
                        env_masked_logits, eff_in, env_mask=env_mask
                    )
                    self.assertEqual(int(proj.argmax(dim=-1).item()), 0)
                    self.assertLess(float(proj[0, 4].item()), -1e8)
                    self.assertTrue(torch.isfinite(proj).all())

    def test_fallback_priority_matches_env_mask_rules(self) -> None:
        for n_actions in (7, 9):
            # env allows [2, 3], disjoint shield -> picks 3 (from fallback_order=(4, 3, 0))
            env_23 = torch.zeros((1, n_actions), dtype=torch.bool)
            env_23[0, [2, 3]] = True
            res_23 = ensure_feasible_mask_torch(torch.zeros_like(env_23), env_mask=env_23)
            self.assertEqual(torch.nonzero(res_23[0]).squeeze(-1).tolist(), [3])

            logits_23, _, eff_23, _ = apply_action_mask_and_projection(
                torch.zeros((1, n_actions)),
                use_action_mask=True,
                use_ordered_projection=True,
                env_mask=env_23,
                shield_mask=~env_23,
            )
            self.assertEqual(int(logits_23.argmax(dim=-1).item()), 3)
            self.assertFalse(bool((eff_23 & ~env_23).any()))

            # env allows [1, 2], disjoint shield -> picks 1 (first valid in env_mask)
            env_12 = torch.zeros((1, n_actions), dtype=torch.bool)
            env_12[0, [1, 2]] = True
            res_12 = ensure_feasible_mask_torch(torch.zeros_like(env_12), env_mask=env_12)
            self.assertEqual(torch.nonzero(res_12[0]).squeeze(-1).tolist(), [1])

            logits_12, _, eff_12, _ = apply_action_mask_and_projection(
                torch.zeros((1, n_actions)),
                use_action_mask=True,
                use_ordered_projection=True,
                env_mask=env_12,
                shield_mask=~env_12,
            )
            self.assertEqual(int(logits_12.argmax(dim=-1).item()), 1)
            self.assertFalse(bool((eff_12 & ~env_12).any()))

            # env all False -> falls back to 4 (preserving test_rl_algos.py:260 behavior)
            env_empty = torch.zeros((1, n_actions), dtype=torch.bool)
            res_empty = ensure_feasible_mask_torch(torch.zeros_like(env_empty), env_mask=env_empty)
            self.assertEqual(torch.nonzero(res_empty[0]).squeeze(-1).tolist(), [4])

            res_none = ensure_feasible_mask_torch(torch.zeros((2, n_actions), dtype=torch.bool))
            self.assertEqual(res_none.nonzero(as_tuple=False)[:, 1].tolist(), [4, 4])

    def test_arbitrary_shapes_and_mixed_batches(self) -> None:
        # 1D (A,)
        env_1d = torch.tensor([True, False, False, False, False, False, False], dtype=torch.bool)
        eff_1d = ensure_feasible_mask_torch(torch.zeros_like(env_1d), env_mask=env_1d)
        self.assertEqual(eff_1d.shape, (7,))
        self.assertEqual(torch.nonzero(eff_1d).squeeze(-1).tolist(), [0])

        # 2D (B, A) mixed feasible and empty rows
        env_2d = torch.tensor(
            [
                [True, False, False, False, False, False, False],  # empty inter -> 0
                [False, False, True, True, False, False, False],   # empty inter -> 3
                [False, True, True, False, False, False, False],   # empty inter -> 1
                [False, False, False, False, False, False, False], # env empty -> 4
                [True, True, False, False, True, False, False],    # feasible inter [1] -> unchanged
            ],
            dtype=torch.bool,
        )
        shd_2d = torch.tensor(
            [
                [False, True, True, True, True, True, True],
                [True, True, False, False, True, True, True],
                [True, False, False, True, True, True, True],
                [False, False, False, False, False, False, False],
                [False, True, False, False, False, False, False],
            ],
            dtype=torch.bool,
        )
        expected_2d = torch.tensor(
            [
                [True, False, False, False, False, False, False],
                [False, False, False, True, False, False, False],
                [False, True, False, False, False, False, False],
                [False, False, False, False, True, False, False],
                [False, True, False, False, False, False, False],
            ],
            dtype=torch.bool,
        )
        got_2d = ensure_feasible_mask_torch(env_2d & shd_2d, env_mask=env_2d)
        self.assertTrue(torch.equal(got_2d, expected_2d))

        # 3D (T, B, A) with autograd through apply_action_mask_and_projection
        env_3d = torch.stack([env_2d, env_2d], dim=0)
        shd_3d = torch.stack([shd_2d, shd_2d], dim=0)
        raw_3d = torch.randn((2, 5, 7), requires_grad=True)
        logits_3d, _, eff_3d, _ = apply_action_mask_and_projection(
            raw_3d,
            use_action_mask=True,
            use_ordered_projection=True,
            env_mask=env_3d,
            shield_mask=shd_3d,
        )
        self.assertEqual(eff_3d.shape, (2, 5, 7))
        self.assertTrue(torch.equal(eff_3d, torch.stack([expected_2d, expected_2d], dim=0)))
        torch.log_softmax(logits_3d, dim=-1).sum().backward()
        self.assertTrue(torch.isfinite(raw_3d.grad).all())

    def test_exact_parity_with_ensure_feasible_mask_np(self) -> None:
        rng = np.random.default_rng(12345)
        for n_actions in (3, 7, 9):
            fallback_orders: list[tuple[int, ...]] = [(4, 3, 0)]
            if n_actions >= 5:
                fallback_orders.append((2, 0, 4))
                fallback_orders.append((99, 3, 0))
            for fallback_order in fallback_orders:
                for shape in ((n_actions,), (32, n_actions), (4, 8, n_actions)):
                    env_np = rng.random(shape) < 0.35
                    shd_np = rng.random(shape) < 0.35
                    # Force several all-False env rows and disjoint rows when batched.
                    if len(shape) == 2:
                        env_np[0] = False
                        env_np[1] = False
                        env_np[1, 0] = True
                        shd_np[1] = ~env_np[1]
                    elif len(shape) == 3:
                        env_np[0, 0] = False
                        env_np[0, 1] = False
                        env_np[0, 1, 0] = True
                        shd_np[0, 1] = ~env_np[0, 1]

                    env_t = torch.from_numpy(env_np)
                    shd_t = torch.from_numpy(shd_np)
                    got_t = ensure_feasible_mask_torch(
                        env_t & shd_t,
                        fallback_order=fallback_order,
                        env_mask=env_t,
                    ).numpy()

                    # ensure_feasible_mask_np supports 1D and 2D; flatten leading dims for 3D.
                    if env_np.ndim == 3:
                        flat_shape = (-1, n_actions)
                        exp_np = ensure_feasible_mask_np(
                            env_np.reshape(flat_shape),
                            shd_np.reshape(flat_shape),
                            fallback_order=fallback_order,
                        ).reshape(shape)
                    else:
                        exp_np = ensure_feasible_mask_np(
                            env_np, shd_np, fallback_order=fallback_order
                        )

                    # When fallback_order[0] is out of bounds, match torch valid-fallback check.
                    if 0 <= fallback_order[0] < n_actions:
                        np.testing.assert_array_equal(got_t, exp_np)
                    else:
                        # Only empty-env rows can differ if fallback_order[0] is out of bounds.
                        non_empty_env = np.any(env_np, axis=-1, keepdims=True)
                        np.testing.assert_array_equal(
                            np.where(non_empty_env, got_t, True),
                            np.where(non_empty_env, exp_np, True),
                        )
                        empty_env = ~np.any(env_np, axis=-1)
                        if np.any(empty_env):
                            expected_fb = next(
                                (i for i in fallback_order if 0 <= i < n_actions), 0
                            )
                            self.assertTrue(bool(got_t[empty_env, expected_fb].all()))
                            self.assertEqual(
                                int(got_t[empty_env].sum()),
                                int(empty_env.sum()),
                            )

    def test_backward_compat_env_mask_none(self) -> None:
        raw = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
        eff_empty = torch.zeros((1, 7), dtype=torch.bool)
        logits, _, eff, _ = apply_action_mask_and_projection(
            raw,
            use_action_mask=True,
            use_ordered_projection=False,
            env_mask=None,
            eff_mask=eff_empty,
        )
        self.assertEqual(int(eff.nonzero(as_tuple=False)[0, 1].item()), 4)
        self.assertEqual(int(logits.argmax(dim=-1).item()), 4)

        proj = ordered_shield_project_logits(raw, eff_empty)
        self.assertEqual(int(proj.argmax(dim=-1).item()), 4)


if __name__ == "__main__":
    unittest.main()
