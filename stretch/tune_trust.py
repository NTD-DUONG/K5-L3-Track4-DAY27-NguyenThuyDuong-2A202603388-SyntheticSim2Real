"""Chạy từ thư mục gốc bằng python -m stretch.tune_trust."""
import numpy as np

from lib.model import train_detector_head
from starter import label_trust, mixing
from stretch.common import Experiment


def tune(g):
    # Tính IoU một lần. Chỉ dùng nhãn kiểm tay để đánh giá độ sạch.
    boxes = g["verifier_boxes"]
    valid = (label_trust.box_area(boxes) > 0) & (g["ghost_count"] == 0)
    overlap = label_trust.box_iou(g["prompt_boxes"], boxes)
    best = None
    for i in range(101):
        passed = valid & (overlap >= i / 100)
        for j in range(101):
            keep = passed & (g["verifier_scores"] >= j / 100)
            quality = label_trust.audit_filter_quality(keep, g["audit_mask"], g["audit_is_clean"])
            if quality["clean_precision_kept"] < 0.98:
                continue
            key = (quality["kept_in_audit"], int(keep.sum()), -abs(i - 60) - abs(j - 55))
            if best is None or key > best[0]:
                best = key, i / 100, j / 100
    if best is None:
        raise ValueError("Không có cặp ngưỡng đạt precision 98%")
    return best[1:]


def main():
    exp = Experiment()
    g = exp.gen
    print("audit", g["audit_mask"].sum())
    for thresholds in [(0.60, 0.55), tune(g)]:
        mask, report = label_trust.filter_label_trust(g, *thresholds)
        quality = label_trust.audit_filter_quality(mask, g["audit_mask"], g["audit_is_clean"])
        X, y = exp.pool(*thresholds)
        rows = exp.sweep(X, y)
        alpha = exp.best(rows)
        model = train_detector_head(*mixing.make_same_budget_mix(*exp.train, X, y, alpha))
        cal = mixing.calibrate_decision_threshold(exp.y, model.predict_proba(exp.X), exp.slices)
        print(thresholds, quality, report, "dedup", len(y) - len(exp.sim_y))
        print("alpha, recall", [(r["alpha"], round(r["night_rain_recall"], 5)) for r in rows])
        print("selected", alpha, cal)


if __name__ == "__main__":
    main()
