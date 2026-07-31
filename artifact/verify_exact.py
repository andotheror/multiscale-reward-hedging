"""Finite-precision sanity check for the multiscale hedging proof.

This is not evidence for the theorem.  It checks the exact invariants used in its
proof on randomized finite contextual-recommendation transcripts.
"""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np


def grid_cover(d: int, eps: float) -> np.ndarray:
    # Spacing 2 eps gives an eps-cover of [-1,1]^d in l_infinity.
    axis = np.linspace(-1.0, 1.0, int(round(1.0 / eps)) + 1)
    return np.asarray(list(itertools.product(axis, repeat=d)), dtype=np.float64)


def run(seed: int, d: int, actions: int, rounds: int, scales: int) -> dict:
    rng = np.random.default_rng(seed)
    target = rng.uniform(-1.0, 1.0, size=d)
    centers = []
    weights = []
    epsilons = []
    target_proxy = []
    initial_proxy_weight = []

    for j in range(1, scales + 1):
        eps = 2.0 ** (-j - 1)
        cover = grid_cover(d, eps)
        alpha = 2.0**(-j)
        w = np.full(len(cover), alpha / len(cover), dtype=np.float64)
        idx = int(np.argmin(np.max(np.abs(cover - target[None, :]), axis=1)))
        assert np.max(np.abs(cover[idx] - target)) <= eps + 1e-12
        centers.append(cover)
        weights.append(w)
        epsilons.append(eps)
        target_proxy.append(idx)
        initial_proxy_weight.append(w[idx])

    previous_total = float(sum(np.sum(w) for w in weights))
    losses = []
    bad_counts = np.zeros(scales, dtype=int)

    for _ in range(rounds):
        # Coordinate range 1/d makes every action-set l1 diameter at most one.
        phi = rng.uniform(0.0, 1.0 / d, size=(actions, d))
        target_scores = phi @ target
        demo = int(np.argmax(target_scores))

        votes = np.zeros(actions, dtype=np.float64)
        good_masks = []
        for cover, w, eps in zip(centers, weights, epsilons):
            scores = cover @ phi.T
            gaps = np.max(scores, axis=1, keepdims=True) - scores
            good = gaps <= eps + 1e-12
            votes += good.T @ w
            good_masks.append(good)

        prediction = int(np.argmax(votes))
        loss = float(target_scores[demo] - target_scores[prediction])
        losses.append(loss)

        for s, (w, good) in enumerate(zip(weights, good_masks)):
            demo_good = good[:, demo]
            prediction_good = good[:, prediction]
            old_proxy = w[target_proxy[s]]
            w[~demo_good] = 0.0
            w[demo_good & ~prediction_good] *= 2.0
            if loss > 2.0 * epsilons[s] + 1e-12:
                bad_counts[s] += 1
                assert w[target_proxy[s]] >= 2.0 * old_proxy - 1e-14

        total = float(sum(np.sum(w) for w in weights))
        assert total <= previous_total + 1e-10
        previous_total = total

    losses_arr = np.asarray(losses)
    threshold_bounds = []
    for s, (cover, eps, idx, w0) in enumerate(
        zip(centers, epsilons, target_proxy, initial_proxy_weight)
    ):
        empirical = int(np.sum(losses_arr > 2.0 * eps + 1e-12))
        proof_bound = float(np.log2(1.0 / w0))
        assert empirical == bad_counts[s]
        assert empirical <= proof_bound + 1e-10
        assert weights[s][idx] <= previous_total + 1e-10
        threshold_bounds.append(
            {
                "scale": s + 1,
                "epsilon": eps,
                "cover_size": len(cover),
                "large_gap_rounds": empirical,
                "proof_bound": proof_bound,
            }
        )

    truncated_entropy_bound = sum(
        2.0 ** (-j)
        * (np.log2(len(centers[j - 1])) + j)
        for j in range(1, scales + 1)
    ) + rounds * 2.0 ** (-scales)
    assert float(np.sum(losses_arr)) <= truncated_entropy_bound + 1e-9

    return {
        "seed": seed,
        "dimension": d,
        "rounds": rounds,
        "scales": scales,
        "cumulative_gap": float(np.sum(losses_arr)),
        "truncated_entropy_bound": float(truncated_entropy_bound),
        "final_total_weight": previous_total,
        "threshold_checks": threshold_bounds,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dimension", type=int, default=2)
    parser.add_argument("--actions", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument("--scales", type=int, default=6)
    args = parser.parse_args()
    result = run(args.seed, args.dimension, args.actions, args.rounds, args.scales)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
