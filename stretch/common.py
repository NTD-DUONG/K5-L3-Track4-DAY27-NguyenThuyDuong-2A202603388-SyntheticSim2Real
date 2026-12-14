"""Dùng cùng tập kiểm định, ngân sách và seed mô phỏng với CP5."""
from pathlib import Path

import numpy as np

from lib.io import load_pack
from lib.model import train_detector_head
from run import ALPHAS, MAX_DAY_DROP
from starter import audit, curation, label_trust, mixing, sim_adapt


class Experiment:
    def __init__(self):
        pack = load_pack(Path(__file__).resolve().parents[1] / "data/my_data")
        real, self.gen, sim = pack.real, pack.gen, pack.sim
        val = real["honest_val_mask"].astype(bool)
        self.train = real["emb"][~val], real["label"][~val]
        self.X = real["emb"][val]
        self.y = real["label"][val]
        self.slices = real["slice_id"][val]
        clean, self.sim_y, _ = sim_adapt.sanitize_sim_pool(sim["emb"], sim["label"])
        gap = sim_adapt.estimate_real_gap(clean, real["unlabeled_night_rain_emb"])
        self.sim = sim_adapt.apply_targeted_dr(clean, gap, seed=12)

    def pool(self, iou=0.60, score=0.55):
        g = self.gen
        mask, _ = label_trust.filter_label_trust(g, iou, score)
        keep, _ = curation.dedup_and_decontaminate(g["emb"], mask, self.X)
        return np.vstack((g["emb"][keep], self.sim)), np.r_[g["label"][keep], self.sim_y]

    def sweep(self, X, y):
        rows = []
        for alpha in ALPHAS:
            mixed = mixing.make_same_budget_mix(*self.train, X, y, alpha)
            assert np.isclose(mixed[2].sum(), len(self.train[1]))
            probs = train_detector_head(*mixed).predict_proba(self.X)
            metrics = audit.slice_metrics(self.y, probs, self.slices)["per_slice"]
            rows.append(dict(alpha=alpha, night_rain_recall=metrics["night_rain"]["recall"],
                             day_clear_recall=metrics["day_clear"]["recall"],
                             day_clear_f1=metrics["day_clear"]["f1"]))
        return rows

    def best(self, rows):
        return mixing.select_mix_ratio(rows, MAX_DAY_DROP)["selected_alpha"]
