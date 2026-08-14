#!/usr/bin/env python3
"""Exact robust multiscale hedging on a deterministic MovieLens 100K trace.

The experiment is an audit of the theorem, not a recommender benchmark.  A
rank-two matrix factorization defines a continuous reward family.  The online
learner receives menus and only the highest-rated movie in each menu.  Target
gaps, used for evaluation but not updates, come from the fitted latent reward.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
MOVIELENS_SHA256 = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"


def ensure_data(path: Path) -> None:
    if path.exists():
        return
    root = path.parent.parent
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "ml-100k.zip"
    urllib.request.urlretrieve(MOVIELENS_URL, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != MOVIELENS_SHA256:
        raise RuntimeError(f"MovieLens archive checksum mismatch: {digest}")
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(root)


def load_ratings(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = np.loadtxt(path, dtype=np.int64)
    return raw[:, 0] - 1, raw[:, 1] - 1, raw[:, 2].astype(np.float64)


def fit_rank_two(
    users: np.ndarray,
    items: np.ndarray,
    ratings: np.ndarray,
    seed: int,
    epochs: int = 35,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Fit biased rank-two matrix factorization by deterministic SGD."""
    rng = np.random.default_rng(seed)
    n_users = int(users.max()) + 1
    n_items = int(items.max()) + 1
    mean = float(ratings.mean())
    bu = np.zeros(n_users)
    bi = np.zeros(n_items)
    U = 0.08 * rng.standard_normal((n_users, 2))
    V = 0.08 * rng.standard_normal((n_items, 2))
    order = np.arange(len(ratings))
    rmse = []
    for epoch in range(epochs):
        rng.shuffle(order)
        lr = 0.025 * (0.94**epoch)
        for k in order:
            u, i, y = users[k], items[k], ratings[k]
            pred = mean + bu[u] + bi[i] + U[u] @ V[i]
            err = y - pred
            old_u = U[u].copy()
            bu[u] += lr * (err - 0.04 * bu[u])
            bi[i] += lr * (err - 0.04 * bi[i])
            U[u] += lr * (err * V[i] - 0.04 * U[u])
            V[i] += lr * (err * old_u - 0.04 * V[i])
        pred_all = mean + bu[users] + bi[items] + np.sum(U[users] * V[items], axis=1)
        rmse.append(float(np.sqrt(np.mean((ratings - pred_all) ** 2))))
    return mean, bu, bi, U, V, rmse


def circular_cover(radius: float) -> np.ndarray:
    """A proper Euclidean radius-cover of the unit circle."""
    n = max(4, int(math.ceil(math.pi / radius)))
    angles = 2.0 * math.pi * np.arange(n) / n
    return np.column_stack((np.cos(angles), np.sin(angles)))


def make_trace(
    item_ids: np.ndarray,
    observed_ratings: np.ndarray,
    target_scores: np.ndarray,
    rounds: int,
    menu_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    menus = np.empty((rounds, menu_size), dtype=np.int64)
    demos = np.empty(rounds, dtype=np.int64)
    for t in range(rounds):
        local = rng.choice(len(item_ids), size=menu_size, replace=False)
        menus[t] = item_ids[local]
        values = observed_ratings[local]
        best = np.flatnonzero(values == values.max())
        # Resolve rating ties without consulting the hidden latent target.
        chosen_local = int(best[np.argmin(item_ids[local[best]])])
        demos[t] = item_ids[local[chosen_local]]
    return menus, demos


def multiscale(
    base: np.ndarray,
    features: np.ndarray,
    target_direction: np.ndarray,
    menus: np.ndarray,
    demos: np.ndarray,
    gamma: float = 0.5,
) -> dict:
    rounds, menu_size = menus.shape
    levels = int(math.ceil(math.log2(rounds)))
    centers_parts, theta_parts, level_parts, count_parts = [], [], [], []
    for j in range(1, levels + 1):
        theta = 2.0 ** (-j)
        rho = theta / 3.0
        centers = circular_cover(rho)
        centers_parts.append(centers)
        theta_parts.append(np.full(len(centers), theta))
        level_parts.append(np.full(len(centers), j, dtype=np.int64))
        count_parts.append(len(centers))
    centers = np.vstack(centers_parts)
    theta = np.concatenate(theta_parts)
    level = np.concatenate(level_parts)
    counts = np.asarray(count_parts)
    prior_norm = sum(2.0 ** (-j) for j in range(1, levels + 1))
    weights = np.concatenate(
        [np.full(n, (2.0 ** (-j)) / (prior_norm * n)) for j, n in enumerate(counts, 1)]
    )

    target_score = base + features @ target_direction
    losses, demo_losses, predictions, potentials = [], [], [], []
    level_bad_prediction = np.zeros(levels, dtype=np.int64)
    level_bad_demo = np.zeros(levels, dtype=np.int64)
    for menu, demo in zip(menus, demos):
        proxy_scores = base[menu][None, :] + centers @ features[menu].T
        proxy_gaps = proxy_scores.max(axis=1, keepdims=True) - proxy_scores
        good = proxy_gaps <= (2.0 * theta / 3.0)[:, None] + 1e-14
        votes = weights @ good
        pred_local = int(np.flatnonzero(votes == votes.max())[0])
        pred = int(menu[pred_local])
        demo_local = int(np.flatnonzero(menu == demo)[0])

        best_target = float(target_score[menu].max())
        losses.append(best_target - float(target_score[pred]))
        demo_losses.append(best_target - float(target_score[demo]))
        predictions.append(pred)

        bad_pred = ~good[:, pred_local]
        bad_demo = ~good[:, demo_local]
        for j in range(1, levels + 1):
            mask = level == j
            level_bad_prediction[j - 1] += int(bad_pred[mask].sum())
            level_bad_demo[j - 1] += int(bad_demo[mask].sum())
        weights *= np.where(bad_pred, 1.0 + gamma, 1.0)
        weights *= np.where(bad_demo, 1.0 - gamma, 1.0)
        potentials.append(float(weights.sum()))

    losses = np.asarray(losses)
    demo_losses = np.asarray(demo_losses)
    log_entropy = sum((2.0 ** (-j)) * math.log(n) for j, n in enumerate(counts, 1))
    a_gamma = math.log(1.0 / (1.0 - gamma)) / math.log(1.0 + gamma)
    finite_certificate = (
        6.0 * a_gamma * float(demo_losses.sum())
        + (log_entropy + 2.0 * math.log(2.0)) / math.log(1.0 + gamma)
        + 1.0
    )
    return {
        "losses": losses,
        "demo_losses": demo_losses,
        "predictions": np.asarray(predictions),
        "potentials": np.asarray(potentials),
        "proxy_counts": counts,
        "total_proxies": int(len(centers)),
        "finite_certificate": finite_certificate,
        "level_bad_prediction": level_bad_prediction,
        "level_bad_demo": level_bad_demo,
    }


def fixed_scale(
    base: np.ndarray,
    features: np.ndarray,
    target_direction: np.ndarray,
    menus: np.ndarray,
    demos: np.ndarray,
    level: int,
    gamma: float = 0.5,
) -> float:
    theta = 2.0 ** (-level)
    centers = circular_cover(theta / 3.0)
    weights = np.ones(len(centers)) / len(centers)
    target_score = base + features @ target_direction
    total = 0.0
    for menu, demo in zip(menus, demos):
        scores = base[menu][None, :] + centers @ features[menu].T
        gaps = scores.max(axis=1, keepdims=True) - scores
        good = gaps <= 2.0 * theta / 3.0 + 1e-14
        votes = weights @ good
        pred_local = int(np.flatnonzero(votes == votes.max())[0])
        demo_local = int(np.flatnonzero(menu == demo)[0])
        target_menu = target_score[menu]
        total += float(target_menu.max() - target_menu[pred_local])
        weights *= np.where(~good[:, pred_local], 1.0 + gamma, 1.0)
        weights *= np.where(~good[:, demo_local], 1.0 - gamma, 1.0)
    return total


def proper_online(
    base: np.ndarray,
    features: np.ndarray,
    target_direction: np.ndarray,
    menus: np.ndarray,
    demos: np.ndarray,
    eta: float = 0.25,
) -> np.ndarray:
    """Projected pairwise-hinge baseline using only demonstrated comparisons."""
    w = np.array([1.0, 0.0])
    target_score = base + features @ target_direction
    losses = []
    for t, (menu, demo) in enumerate(zip(menus, demos), 1):
        scores = base[menu] + features[menu] @ w
        pred_local = int(np.flatnonzero(scores == scores.max())[0])
        target_menu = target_score[menu]
        losses.append(float(target_menu.max() - target_menu[pred_local]))
        demo_local = int(np.flatnonzero(menu == demo)[0])
        for alt_local in range(len(menu)):
            if alt_local == demo_local:
                continue
            margin = (
                base[demo]
                - base[menu[alt_local]]
                + w @ (features[demo] - features[menu[alt_local]])
            )
            if margin < 0.02:
                w += (eta / math.sqrt(t)) * (features[demo] - features[menu[alt_local]])
        norm = np.linalg.norm(w)
        if norm > 1e-12:
            w /= norm
    return np.asarray(losses)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("movielens/ml-100k/u.data"))
    parser.add_argument("--outdir", type=Path, default=Path("movielens_results"))
    parser.add_argument("--rounds", type=int, default=256)
    parser.add_argument("--menu-size", type=int, default=10)
    parser.add_argument("--users", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()

    start = time.perf_counter()
    ensure_data(args.data)
    users, items, ratings = load_ratings(args.data)
    mean, bu, bi, U, V, rmse = fit_rank_two(users, items, ratings, args.seed)
    factorization_seconds = time.perf_counter() - start
    counts = np.bincount(users)
    target_users = np.argsort(counts)[::-1][: args.users]
    rows, multiscale_paths, demo_paths, proper_paths = [], [], [], []
    audit_start = time.perf_counter()
    for user_rank, target_user in enumerate(target_users):
        mask = users == target_user
        rated_items = items[mask]
        observed = ratings[mask]
        direction = U[target_user] / np.linalg.norm(U[target_user])
        radius = float(np.linalg.norm(U[target_user]))

        # This user-specific scaling applies to the full fixed-radius reward
        # family.  It bounds every gap by one and the direction-to-gap map by one.
        raw_base = bi.copy()
        raw_features = radius * V
        gap_bound = float(
            np.ptp(raw_base) + 2.0 * np.max(np.linalg.norm(raw_features, axis=1))
        )
        base = raw_base / gap_bound
        features = raw_features / gap_bound
        target_scores = base + features @ direction
        menus, demos = make_trace(
            rated_items,
            observed,
            target_scores,
            args.rounds,
            args.menu_size,
            args.seed + 1 + user_rank,
        )
        result = multiscale(base, features, direction, menus, demos, args.gamma)
        proper_losses = proper_online(base, features, direction, menus, demos)
        multiscale_paths.append(result["losses"])
        demo_paths.append(result["demo_losses"])
        proper_paths.append(proper_losses)
        rows.append(
            {
                "user_one_indexed": int(target_user + 1),
                "ratings": int(mask.sum()),
                "normalizing_gap_bound": gap_bound,
                "direction_gap_lipschitz_upper_bound": float(
                    2.0 * np.max(np.linalg.norm(raw_features, axis=1)) / gap_bound
                ),
                "multiscale_cumulative_gap": float(result["losses"].sum()),
                "demonstrator_cumulative_gap": float(result["demo_losses"].sum()),
                "proper_pairwise_hinge_cumulative_gap": float(proper_losses.sum()),
                "finite_robust_certificate": float(result["finite_certificate"]),
                "maximum_potential": float(result["potentials"].max()),
            }
        )
    audit_seconds = time.perf_counter() - audit_start

    multiscale_paths = np.asarray(multiscale_paths)
    demo_paths = np.asarray(demo_paths)
    proper_paths = np.asarray(proper_paths)
    multiscale_totals = multiscale_paths.sum(axis=1)
    demo_totals = demo_paths.sum(axis=1)
    proper_totals = proper_paths.sum(axis=1)
    levels = int(math.ceil(math.log2(args.rounds)))
    proxy_counts = [len(circular_cover(2.0 ** (-j) / 3.0)) for j in range(1, levels + 1)]
    summary = {
        "seed": args.seed,
        "rounds": args.rounds,
        "menu_size": args.menu_size,
        "number_of_users": args.users,
        "user_selection": "most ratings, deterministic descending count",
        "rank": 2,
        "gamma": args.gamma,
        "factorization_final_rmse": rmse[-1],
        "factorization_rmse_by_epoch": rmse,
        "factorization_seconds": factorization_seconds,
        "online_audit_seconds": audit_seconds,
        "total_proxies_per_user": int(sum(proxy_counts)),
        "proxy_counts": proxy_counts,
        "mean_multiscale_cumulative_gap": float(multiscale_totals.mean()),
        "mean_demonstrator_cumulative_gap": float(demo_totals.mean()),
        "mean_proper_pairwise_hinge_cumulative_gap": float(proper_totals.mean()),
        "median_multiscale_cumulative_gap": float(np.median(multiscale_totals)),
        "median_demonstrator_cumulative_gap": float(np.median(demo_totals)),
        "median_proper_pairwise_hinge_cumulative_gap": float(np.median(proper_totals)),
        "multiscale_wins_vs_demonstrator": int(np.sum(multiscale_totals < demo_totals)),
        "multiscale_wins_vs_proper_pairwise_hinge": int(
            np.sum(multiscale_totals < proper_totals)
        ),
        "all_potentials_at_most_one": bool(max(row["maximum_potential"] for row in rows) <= 1.0 + 1e-12),
        "per_user": rows,
    }
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "movielens_audit.json").write_text(json.dumps(summary, indent=2) + "\n")

    x = np.arange(1, args.rounds + 1)
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    for paths, label, width in [
        (multiscale_paths, "robust multiscale", 2.2),
        (proper_paths, "proper pairwise hinge", 1.8),
        (demo_paths, "demonstrated-rating policy", 1.8),
    ]:
        cumulative = np.cumsum(paths, axis=1)
        mean_path = cumulative.mean(axis=0)
        lo, hi = np.quantile(cumulative, [0.1, 0.9], axis=0)
        line = ax.plot(x, mean_path, label=label, lw=width)[0]
        ax.fill_between(x, lo, hi, color=line.get_color(), alpha=0.12, linewidth=0)
    ax.set_xlabel("round")
    ax.set_ylabel("cumulative latent target gap")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.outdir / "movielens_audit.pdf")
    fig.savefig(args.outdir / "movielens_audit.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
