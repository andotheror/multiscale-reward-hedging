#!/usr/bin/env python3
"""Finite two-action stress test for multiscale reward hedging.

The instance uses unit-vector rewards r_w(phi,a)=a<w,v_phi>/2, a in {-1,+1}.
At each round an adaptive adversary selects, from a fixed logarithmic probe set,
the largest-gap context on which the current learner is wrong.  The script
compares the finite multiscale hierarchy with single-tolerance variants.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def circular_cover(epsilon: float) -> np.ndarray:
    """Return a proper Euclidean epsilon-cover of the unit circle."""
    count = int(np.ceil(np.pi / (2.0 * np.arcsin(epsilon / 2.0))))
    angles = 2.0 * np.pi * np.arange(count) / count
    return np.column_stack((np.cos(angles), np.sin(angles)))


def probe_angles(target: float, depth: int, jitter: float) -> np.ndarray:
    """Contexts at both decision boundaries and every geometric resolution."""
    offsets = jitter * 2.0 ** (-np.arange(depth + 9))
    angles: list[float] = []
    for boundary in (target + np.pi / 2.0, target - np.pi / 2.0):
        for offset in offsets:
            angles.extend((boundary + offset, boundary - offset))
    angles.extend((target, target + np.pi))
    return np.asarray(angles)


def run_hedge(
    horizon: int,
    depth: int,
    target: float,
    jitter: float,
    single_tolerance: float | None = None,
) -> tuple[np.ndarray, int, float]:
    """Run hard reward hedging against its adaptive finite-probe adversary."""
    if single_tolerance is None:
        tolerances = 2.0 ** (-np.arange(1, depth + 1) - 1.0)
        priors = 2.0 ** (-np.arange(1, depth + 1, dtype=float))
        priors /= priors.sum()
    else:
        tolerances = np.asarray([single_tolerance])
        priors = np.asarray([1.0])

    centers: list[np.ndarray] = []
    eps_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    cover_sizes: list[int] = []
    for epsilon, prior in zip(tolerances, priors):
        cover = circular_cover(float(epsilon))
        centers.append(cover)
        eps_parts.append(np.full(len(cover), epsilon))
        weight_parts.append(np.full(len(cover), prior / len(cover)))
        cover_sizes.append(len(cover))

    center = np.vstack(centers)
    epsilon = np.concatenate(eps_parts)
    weight = np.concatenate(weight_parts)
    angles = probe_angles(target, depth, jitter)
    context = np.column_stack((np.cos(angles), np.sin(angles)))
    center_scores = center @ context.T
    vote_difference = (
        (center_scores > epsilon[:, None]).astype(np.float64)
        - (center_scores < -epsilon[:, None]).astype(np.float64)
    )
    target_scores = np.cos(angles - target)
    losses = np.zeros(horizon)

    for round_index in range(horizon):
        prediction = np.where(weight @ vote_difference >= 0.0, 1.0, -1.0)
        demonstration = np.where(target_scores >= 0.0, 1.0, -1.0)
        candidate_loss = np.where(
            prediction != demonstration, np.abs(target_scores), 0.0
        )
        loss = float(candidate_loss.max())
        if loss <= 1e-15:
            break
        chosen = int(np.flatnonzero(candidate_loss >= loss - 1e-14)[0])
        losses[round_index] = loss

        scores = center_scores[:, chosen]
        predicted_gap = np.maximum(0.0, -prediction[chosen] * scores)
        demonstrated_gap = np.maximum(0.0, -demonstration[chosen] * scores)
        predicts_good = predicted_gap <= epsilon + 1e-12
        demo_good = demonstrated_gap <= epsilon + 1e-12
        weight = np.where(
            ~demo_good,
            0.0,
            np.where(demo_good & ~predicts_good, 2.0 * weight, weight),
        )
        if weight.sum() > 1.0 + 1e-9:
            raise AssertionError("shared potential increased")

    if single_tolerance is None:
        certificate = 3.0 + sum(
            (2.0 ** -j) * np.log2(size)
            for j, size in enumerate(cover_sizes, start=1)
        )
    else:
        certificate = np.log2(cover_sizes[0]) + 2.0 * horizon * single_tolerance
    return losses, len(center), float(certificate)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("results"))
    parser.add_argument("--horizon", type=int, default=512)
    parser.add_argument("--seeds", type=int, default=12)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    depth = int(np.ceil(np.log2(args.horizon)))
    fixed = {
        r"fixed $\epsilon=1/4$": 1.0 / 4.0,
        r"fixed $\epsilon=1/32$": 1.0 / 32.0,
    }
    oracle_name = "best fixed in hindsight"
    names = ["multiscale", *fixed, oracle_name]
    curves = {name: [] for name in names}
    proxy_counts: dict[str, int] = {}
    certificates: dict[str, float] = {}
    oracle_counts: list[int] = []
    oracle_certificates: list[float] = []
    oracle_tolerances: list[float] = []

    rng = np.random.default_rng(20260730)
    for _ in range(args.seeds):
        target = float(rng.uniform(0.0, 2.0 * np.pi))
        jitter = float(rng.uniform(0.8, 1.2))
        losses, count, bound = run_hedge(
            args.horizon, depth, target, jitter
        )
        curves["multiscale"].append(np.cumsum(losses))
        proxy_counts["multiscale"] = count
        certificates["multiscale"] = bound
        for name, epsilon in fixed.items():
            losses, count, bound = run_hedge(
                args.horizon, depth, target, jitter, epsilon
            )
            curves[name].append(np.cumsum(losses))
            proxy_counts[name] = count
            certificates[name] = bound
        fixed_candidates = []
        for level in range(1, depth + 1):
            epsilon = 2.0 ** (-level - 1)
            losses, count, bound = run_hedge(
                args.horizon, depth, target, jitter, epsilon
            )
            fixed_candidates.append((np.cumsum(losses), count, bound, epsilon))
        best_curve, count, bound, epsilon = min(
            fixed_candidates, key=lambda item: item[0][-1]
        )
        curves[oracle_name].append(best_curve)
        oracle_counts.append(count)
        oracle_certificates.append(bound)
        oracle_tolerances.append(epsilon)

    rounds = np.arange(1, args.horizon + 1)
    fig, ax = plt.subplots(figsize=(5.25, 3.25))
    colors = ["#1f4e79", "#b03a2e", "#d68910", "#6c3483"]
    for color, name in zip(colors, names):
        values = np.asarray(curves[name])
        mean = values.mean(axis=0)
        lo, hi = np.quantile(values, [0.1, 0.9], axis=0)
        ax.plot(rounds, mean, label=name, color=color, linewidth=1.8)
        ax.fill_between(rounds, lo, hi, color=color, alpha=0.12, linewidth=0)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("rounds")
    ax.set_ylabel("cumulative hidden gap")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(args.outdir / "stress_test.pdf", bbox_inches="tight")
    fig.savefig(args.outdir / "stress_test.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "horizon": args.horizon,
        "seeds": args.seeds,
        "depth": depth,
        "methods": {},
    }
    for name in names:
        values = np.asarray(curves[name])[:, -1]
        record = {
            "mean_cumulative_gap": float(values.mean()),
            "std_cumulative_gap": float(values.std(ddof=1)),
            "min_cumulative_gap": float(values.min()),
            "max_cumulative_gap": float(values.max()),
        }
        if name == oracle_name:
            record.update(
                {
                    "selection": "minimum final gap among the nine hierarchy tolerances for each target",
                    "selected_proxy_counts": oracle_counts,
                    "selected_tolerances": oracle_tolerances,
                    "mean_single_scale_certificate": float(
                        np.mean(oracle_certificates)
                    ),
                }
            )
        else:
            record.update(
                {
                    "proxies": proxy_counts[name],
                    "proof_certificate": certificates[name],
                }
            )
        summary["methods"][name] = record
    (args.outdir / "stress_test.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
