"""Randomized invariant checks for soft multiscale tolerant-proxy updates."""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np


def grid_cover(d: int, radius: float) -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, int(np.ceil(1.0 / radius)) + 1)
    return np.asarray(list(itertools.product(axis, repeat=d)), dtype=np.float64)


def run(seed: int, d: int, actions: int, rounds: int, scales: int, gamma: float) -> dict:
    rng = np.random.default_rng(seed)
    target = rng.uniform(-1.0, 1.0, size=d)
    centers, weights, radii, target_proxy, starts = [], [], [], [], []
    for j in range(1, scales + 1):
        rho = 2.0 ** (-j) / 3.0
        cover = grid_cover(d, rho)
        dist = np.max(np.abs(cover - target[None, :]), axis=1)
        idx = int(np.argmin(dist))
        assert dist[idx] <= rho + 1e-12
        w = np.full(len(cover), 2.0 ** (-j) / len(cover))
        centers.append(cover)
        weights.append(w)
        radii.append(rho)
        target_proxy.append(idx)
        starts.append(float(w[idx]))

    total = float(sum(w.sum() for w in weights))
    learner_gaps, demo_gaps = [], []
    pred_bad = np.zeros(scales, dtype=int)
    demo_bad = np.zeros(scales, dtype=int)
    for _ in range(rounds):
        phi = rng.uniform(0.0, 1.0 / d, size=(actions, d))
        target_scores = phi @ target
        optimal = int(np.argmax(target_scores))
        # Inject variable suboptimality while retaining exact knowledge of its gap.
        if rng.random() < 0.18:
            demo = int(rng.integers(actions))
        else:
            demo = optimal

        votes = np.zeros(actions)
        masks = []
        for cover, w, rho in zip(centers, weights, radii):
            scores = cover @ phi.T
            proxy_gaps = np.max(scores, axis=1, keepdims=True) - scores
            good = proxy_gaps <= 2.0 * rho + 1e-12
            votes += good.T @ w
            masks.append(good)
        prediction = int(np.argmax(votes))
        learner_gaps.append(float(target_scores[optimal] - target_scores[prediction]))
        demo_gaps.append(float(target_scores[optimal] - target_scores[demo]))

        old_total = total
        for s, (w, good) in enumerate(zip(weights, masks)):
            bp = good[:, prediction]
            bd = good[:, demo]
            idx = target_proxy[s]
            pred_bad[s] += int(not bp[idx])
            demo_bad[s] += int(not bd[idx])
            w *= np.where(bp, 1.0, 1.0 + gamma)
            w *= np.where(bd, 1.0, 1.0 - gamma)
        total = float(sum(w.sum() for w in weights))
        assert total <= old_total + 1e-10

    learner_gaps = np.asarray(learner_gaps)
    demo_gaps = np.asarray(demo_gaps)
    agamma = np.log(1.0 / (1.0 - gamma)) / np.log(1.0 + gamma)
    checks = []
    for s, (cover, rho, idx, w0) in enumerate(
        zip(centers, radii, target_proxy, starts)
    ):
        threshold = 3.0 * rho
        large_loss = int(np.sum(learner_gaps > threshold + 1e-12))
        large_demo = int(np.sum(demo_gaps > rho + 1e-12))
        assert large_loss <= pred_bad[s]
        assert demo_bad[s] <= large_demo
        rhs = agamma * large_demo + np.log(1.0 / w0) / np.log(1.0 + gamma)
        assert large_loss <= rhs + 1e-9
        assert weights[s][idx] <= total + 1e-10
        checks.append({
            "scale": s + 1,
            "large_learner_gap_rounds": large_loss,
            "large_demo_gap_rounds": large_demo,
            "threshold_bound": float(rhs),
            "cover_size": len(cover),
        })

    entropy = sum(
        2.0 ** (-j) * np.log(len(centers[j - 1]))
        for j in range(1, scales + 1)
    )
    prior = 2.0 * np.log(2.0)
    robust_bound = (
        6.0 * agamma * float(demo_gaps.sum())
        + (entropy + prior) / np.log(1.0 + gamma)
        + rounds * 2.0 ** (-scales)
    )
    assert float(learner_gaps.sum()) <= robust_bound + 1e-9
    # Check the explicit parameter choice in the near-unit robust corollary.
    worst_optimistic_ratio = 0.0
    for eta in np.geomspace(1e-6, 1.0, 200):
        gamma_eta = eta / 16.0
        beta = 1.0 + eta / 16.0
        c = 1.0 + 16.0 / eta
        kappa = (c - 1.0) / (c + 1.0)
        a_eta = np.log(1.0 / (1.0 - gamma_eta)) / np.log(1.0 + gamma_eta)
        coefficient = beta * a_eta / kappa
        assert coefficient <= 1.0 + eta + 1e-10
        worst_optimistic_ratio = max(
            worst_optimistic_ratio, (coefficient - 1.0) / eta
        )

    return {
        "seed": seed,
        "gamma": gamma,
        "cumulative_learner_gap": float(learner_gaps.sum()),
        "cumulative_demo_gap": float(demo_gaps.sum()),
        "truncated_robust_bound": float(robust_bound),
        "final_total_weight": total,
        "worst_near_unit_coefficient_ratio": worst_optimistic_ratio,
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dimension", type=int, default=2)
    parser.add_argument("--actions", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--scales", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.5)
    args = parser.parse_args()
    print(json.dumps(run(args.seed, args.dimension, args.actions, args.rounds, args.scales, args.gamma), indent=2))


if __name__ == "__main__":
    main()
