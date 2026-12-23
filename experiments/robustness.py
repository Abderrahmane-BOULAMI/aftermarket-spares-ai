"""Same pipeline on five other simulated worlds: does the model's advantage hold?"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spares.pipeline import run  # noqa: E402
from spares.store import LocalStore  # noqa: E402

rows = []
for seed in (1, 2, 3, 4, 5):
    with tempfile.TemporaryDirectory() as d:
        s = run(LocalStore(d), seed=seed, out_dir=None)
    r, f = s["risk"], s["forecast"]["overall"]
    rows.append({"seed": seed, "stockouts_test": r["stockouts"], "pr_auc_model": r["pr_auc_model"],
                 "pr_auc_coverage": r["pr_auc_coverage"], "top50_model": r["budgets"][50]["model_caught"],
                 "top50_coverage": r["budgets"][50]["coverage_caught"],
                 "rule_recall": r["rule"]["recall"], "model_recall_same_alerts": r["model_same_alerts"]["recall"],
                 "wape_lgbm": f["lightgbm"]["wape"], "wape_ma12": f["moving_average_12"]["wape"],
                 "wape_plan": f["ma12_x_flight_plan"]["wape"]})
Path("results/robustness.json").write_text(json.dumps(rows, indent=2))
for r in rows:
    print(r)
