"""Chạy từ thư mục gốc bằng python -m stretch.hard_mining."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lib.model import train_detector_head
from stretch.common import ALPHAS, Experiment


def main():
    exp = Experiment()
    X, y = exp.pool()
    k = len(y) // 2
    probs = train_detector_head(*exp.train).predict_proba(X)
    hard = np.argsort(np.abs(probs - 0.5), kind="stable")[:k]
    hard_rows = exp.sweep(X[hard], y[hard])
    print("pool, k, budget, positives, hard alpha", len(y), k, len(exp.train[1]),
          y[hard].sum(), exp.best(hard_rows))
    random_rows = []
    for seed in range(20):
        idx = np.random.default_rng(seed).choice(len(y), k, replace=False)
        random_rows.append(exp.sweep(X[idx], y[idx]))
    print("random alpha", np.unique([exp.best(r) for r in random_rows], return_counts=True))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, metric, title in zip(axes, ("night_rain_recall", "day_clear_f1", "day_clear_recall"),
                                 ("Recall đêm mưa", "F1 ban ngày", "Recall ban ngày")):
        hard_scores = np.array([row[metric] for row in hard_rows]) * 100
        samples = np.array([[r[metric] for r in rows] for rows in random_rows]) * 100
        avg, sd = samples.mean(axis=0), samples.std(axis=0)
        print(metric, "hard, random, sd")
        print(np.column_stack((hard_scores, avg, sd)).round(2))
        ax.plot(ALPHAS, hard_scores, "o-", color="#ac4624", label="Mẫu khó")
        ax.plot(ALPHAS, avg, "s--", color="#12668a", label="Ngẫu nhiên")
        ax.fill_between(ALPHAS, avg - sd, avg + sd, color="#12668a", alpha=0.16)
        if metric != "night_rain_recall":
            ax.axhline(hard_scores[0] - 4, color="gray", linestyle=":")
        ax.set(title=title + " (%)", xlabel="Tỷ lệ trộn α", xticks=ALPHAS)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend()
    fig.savefig(Path(__file__).with_name("hard_mining.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
