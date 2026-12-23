"""Figures for the README, from the files written by python -m spares."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results"
F = R / "figures"
F.mkdir(exist_ok=True)
S = json.loads((R / "summary.json").read_text())
BLUE, ORANGE, GREY, RED = "#1f5a96", "#e07b39", "#9aa3ab", "#c0392b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# 1. fleet activity, demand and stockouts
land = pd.read_csv(R / "landings.csv").groupby("month")["landings"].sum()
du = pd.read_csv(R / "demand_unmet.csv").set_index("month")
fig, (ax, ax3) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
x = np.arange(len(du))
ax.plot(x, land.reindex(du.index) / 1000, color=GREY, lw=2, label="fleet landings (thousands, left)")
ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
ax2.plot(x, du["demand"], color=BLUE, lw=1.8, label="spares demand (units, right)")
ax.set_ylabel("landings (k)"); ax2.set_ylabel("units")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=9)
ax3.bar(x, du["unmet"], color=RED, alpha=0.75)
ax3.set_ylabel("units not served")
cut = list(du.index).index("2024-12") + 0.5
for a_ in (ax, ax3):
    a_.axvline(cut, color="k", ls=":", lw=1)
ax3.text(cut + 0.5, ax3.get_ylim()[1] * 0.9, "test period", fontsize=9, va="top")
ax3.set_xticks(x[::6]); ax3.set_xticklabels(du.index[::6], rotation=45, ha="right")
ax.set_title("Demand follows the fleet's recovery; the 12-month policy lags and stockouts follow", loc="left")
fig.tight_layout(); fig.savefig(F / "fig1_fleet_demand_stockouts.png", dpi=150); plt.close(fig)

# 2. precision-recall and alert budgets
t = pd.read_csv(R / "risk_test_predictions.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
for score, lab, c in ((t["risk"], f"model (PR-AUC {S['risk']['pr_auc_model']})", BLUE),
                      (-t["coverage"], f"stock coverage (PR-AUC {S['risk']['pr_auc_coverage']})", GREY)):
    p, r, _ = precision_recall_curve(t["stockout_next"], score)
    a.plot(r, p, color=c, lw=2, label=lab)
rule = S["risk"]["rule"]
a.scatter([rule["recall"]], [rule["precision"]], color=ORANGE, zorder=5, label="planner's rule")
a.set_xlabel("share of stockouts caught (recall)"); a.set_ylabel("share of alerts that are real (precision)")
a.legend(frameon=False, fontsize=8); a.set_title("Ranking the parts at risk", loc="left")
bud = S["risk"]["budgets"]
ks = list(bud)
w = 0.38
xk = np.arange(len(ks))
b.bar(xk - w / 2, [bud[k]["model_caught"] for k in ks], w, color=BLUE, label="model")
b.bar(xk + w / 2, [bud[k]["coverage_caught"] for k in ks], w, color=GREY, label="lowest coverage first")
for i, k in enumerate(ks):
    b.text(i - w / 2, bud[k]["model_caught"] + 1, bud[k]["model_caught"], ha="center", fontsize=9)
    b.text(i + w / 2, bud[k]["coverage_caught"] + 1, bud[k]["coverage_caught"], ha="center", fontsize=9)
b.set_xticks(xk); b.set_xticklabels([f"{k} alerts" for k in ks])
b.set_ylabel(f"stockouts caught (of {S['risk']['stockouts']})"); b.legend(frameon=False, fontsize=8)
b.set_title("With a limited number of alerts", loc="left")
fig.tight_layout(); fig.savefig(F / "fig2_risk_ranking.png", dpi=150); plt.close(fig)

# 3. forecast accuracy
fo = S["forecast"]["overall"]
names = {"moving_average_3": "3-month average", "moving_average_12": "12-month average",
         "lightgbm": "LightGBM", "ma12_x_flight_plan": "12-month average\nx flight plan"}
order = sorted(fo, key=lambda k: -fo[k]["wape"])
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh([names[k] for k in order], [fo[k]["wape"] * 100 for k in order],
        color=[BLUE if k == "ma12_x_flight_plan" else GREY for k in order])
for i, k in enumerate(order):
    ax.text(fo[k]["wape"] * 100 + 0.3, i, f"{fo[k]['wape'] * 100:.1f}%", va="center", fontsize=9)
ax.set_xlabel("forecast error, WAPE (%) on the test months"); ax.set_xlim(0, max(v["wape"] for v in fo.values()) * 115)
ax.set_title("Next-month demand per part: the simplest model wins", loc="left")
fig.tight_layout(); fig.savefig(F / "fig3_forecast.png", dpi=150); plt.close(fig)

# 4. data quality funnel
q = S["data_quality"]
steps = [("raw lines", q["raw_lines"]), ("duplicates removed", -q["duplicates_removed"]),
         ("returns set apart", -q["returns_separated"]), ("quarantined", -q["quarantined"]),
         ("clean lines", q["clean_lines"])]
fig, ax = plt.subplots(figsize=(7, 3))
ax.barh([s for s, _ in steps][::-1], [abs(v) for _, v in steps][::-1],
        color=[BLUE, RED, ORANGE, ORANGE, BLUE][::-1])
for i, (_, v) in enumerate(steps[::-1]):
    ax.text(abs(v) + 300, i, f"{abs(v):,}", va="center", fontsize=9)
ax.set_title(f"Order export: {q['part_numbers_fixed']:,} part numbers and {q['dates_fixed']:,} dates fixed, "
             f"{q['units_recovered_pct']}% of units recovered", loc="left", fontsize=9)
ax.set_xlim(0, q["raw_lines"] * 1.15)
fig.tight_layout(); fig.savefig(F / "fig4_data_quality.png", dpi=150); plt.close(fig)
print(sorted(p.name for p in F.glob("*.png")))
