"""Stockout risk (classification) and next-month demand (prediction), compared with simple rules on later months."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .features import FEATURES

SPLIT = "2024-12"   # train on months up to this one, test on the following months


def split(gold: pd.DataFrame):
    return gold[gold["month"] <= SPLIT], gold[gold["month"] > SPLIT]


def rule_flag(df: pd.DataFrame) -> np.ndarray:
    """Planner's rule: alert if the stock available next month does not cover the last 3 months' average."""
    return (df["available_next"] < np.ceil(df["avg3"])).to_numpy()


def train_risk(train: pd.DataFrame, seed: int = 0) -> lgb.LGBMClassifier:
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
    m.fit(train[FEATURES], train["stockout_next"])
    return m


def evaluate_risk(model, test: pd.DataFrame) -> dict:
    y = test["stockout_next"].to_numpy()
    p = model.predict_proba(test[FEATURES])[:, 1]
    flag = rule_flag(test)
    k = int(flag.sum())
    top = np.zeros(len(y), bool)
    top[np.argsort(-p)[:k]] = True
    cov_score = -test["coverage"].to_numpy()

    def pr(sel):
        tp = int((sel & (y == 1)).sum())
        return {"alerts": int(sel.sum()), "stockouts_caught": tp, "recall": round(tp / y.sum(), 3),
                "precision": round(tp / max(sel.sum(), 1), 3)}
    budgets = {}
    for k_b in (50, 100, 150):
        tm = np.argsort(-p)[:k_b]
        tc = np.argsort(-cov_score, kind="stable")[:k_b]
        budgets[k_b] = {"model_caught": int(y[tm].sum()), "coverage_caught": int(y[tc].sum())}
    return {"test_rows": len(y), "test_months": int(test["month"].nunique()), "budgets": budgets, "stockouts": int(y.sum()), "base_rate": round(y.mean(), 4),
            "pr_auc_model": round(average_precision_score(y, p), 3),
            "pr_auc_coverage": round(average_precision_score(y, cov_score), 3),
            "rule": pr(flag), "model_same_alerts": pr(top),
            "importance": dict(sorted(zip(FEATURES, model.booster_.feature_importance("gain").round(0).tolist()),
                                      key=lambda kv: -kv[1])[:8])}, p


def train_forecast(train: pd.DataFrame, seed: int = 0) -> lgb.LGBMRegressor:
    m = lgb.LGBMRegressor(objective="tweedie", n_estimators=500, learning_rate=0.03, num_leaves=31,
                          min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          random_state=seed, verbose=-1)
    m.fit(train[FEATURES], train["demand_next"])
    return m


def wape(y, f) -> float:
    return round(float(np.abs(y - f).sum() / y.sum()), 3)


def evaluate_forecast(model, test: pd.DataFrame) -> dict:
    y = test["demand_next"].to_numpy()
    preds = {"moving_average_12": test["avg12"].to_numpy(), "moving_average_3": test["avg3"].to_numpy(),
             "ma12_x_flight_plan": test["expected_next"].to_numpy(),
             "lightgbm": np.clip(model.predict(test[FEATURES]), 0, None)}
    out = {name: {"wape": wape(y, f), "bias_pct": round(100 * (f.sum() - y.sum()) / y.sum(), 1)}
           for name, f in preds.items()}
    by_seg = {}
    for s, g in test.assign(_f=preds["lightgbm"]).groupby("segment"):
        by_seg[s] = {"lightgbm": wape(g["demand_next"].to_numpy(), g["_f"].to_numpy()),
                     "moving_average_12": wape(g["demand_next"].to_numpy(), g["avg12"].to_numpy())}
    return {"overall": out, "by_segment": by_seg}, preds["lightgbm"]
