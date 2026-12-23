"""End to end: bronze (as received), silver (cleaned), gold (features), then models and the next-month risk list."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import models as M
from .features import FEATURES, build_gold
from .generate import build_world
from .quality import clean_orders, reconcile
from .store import read_table, write_table


def run(store, seed: int = 7, out_dir: str | Path | None = "results") -> dict:
    w = build_world(seed)
    # bronze: everything as received, raw types kept as text
    raw = w.raw_orders.astype(str).assign(ingest_month=w.raw_orders["order_date"].astype(str).str[:7])
    files = write_table(store, "bronze", "orders_raw", raw.drop(columns="ingest_month"))
    for name, df in (("landings", w.landings), ("flight_plan", w.plan), ("stock_snapshots", w.stock),
                     ("parts", w.parts)):
        files += write_table(store, "bronze", name, df)
    # silver: cleaned orders, partitioned by month, plus quarantine and returns
    cq = clean_orders(read_table(store, "bronze", "orders_raw"), set(w.parts["part"]))
    files += write_table(store, "silver", "orders", cq["clean"], partition_by_month="month")
    files += write_table(store, "silver", "orders_quarantine", cq["quarantine"].astype(str))
    files += write_table(store, "silver", "returns", cq["returns"].astype(str))
    # gold: one row per part and month
    orders = read_table(store, "silver", "orders")
    gold = build_gold(orders, read_table(store, "bronze", "stock_snapshots"), read_table(store, "bronze", "parts"),
                      read_table(store, "bronze", "landings"), read_table(store, "bronze", "flight_plan"))
    files += write_table(store, "gold", "part_month", gold, partition_by_month="month")
    train, test = M.split(gold)
    risk_model = M.train_risk(train)
    risk, p = M.evaluate_risk(risk_model, test)
    fc_model = M.train_forecast(train)
    forecast, _ = M.evaluate_forecast(fc_model, test)
    # next-month risk list on the latest month, with the three features that push each score up most
    last = gold[gold["month"] == gold["month"].max()].copy()
    last["risk"] = risk_model.predict_proba(last[FEATURES])[:, 1]
    contrib = risk_model.booster_.predict(last[FEATURES], pred_contrib=True)[:, :-1]
    last["drivers"] = [", ".join(FEATURES[j] for j in np.argsort(-row)[:3]) for row in contrib]
    last["rule_alert"] = M.rule_flag(last)
    risk_list = last.sort_values("risk", ascending=False)[
        ["part", "segment", "family", "risk", "rule_alert", "available_next", "avg3", "expected_next",
         "lead_time", "drivers"]]
    files += write_table(store, "gold", "risk_next_month", risk_list)
    summary = {"data_quality": {**cq["report"], **reconcile(orders, w.orders_true)},
               "lake": {"files_written": files, "gold_rows": len(gold), "parts": len(w.parts),
                        "months": int(w.stock["month"].nunique())},
               "risk": risk, "forecast": forecast, "split": f"train up to {M.SPLIT}, test after"}
    if out_dir:
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        risk_list.to_csv(out / "risk_next_month.csv", index=False)
        test.assign(risk=p)[["part", "month", "segment", "family", "risk", "stockout_next", "coverage"]].to_csv(
            out / "risk_test_predictions.csv", index=False)
        (out / "data_quality_quarantine_sample.csv").write_text(cq["quarantine"].head(30).to_csv(index=False))
        w.landings.groupby(["segment", "month"], as_index=False)["landings"].sum().to_csv(out / "landings.csv", index=False)
        w.stock.groupby("month", as_index=False)[["demand", "unmet"]].sum().to_csv(out / "demand_unmet.csv", index=False)
    return summary
