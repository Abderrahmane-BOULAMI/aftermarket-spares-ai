"""Cleaning the raw order export: every line is kept, fixed, or sent to quarantine with a reason."""
from __future__ import annotations

import re

import pandas as pd

PN = re.compile(r"^(?:SLS[\s-]?)?(\d{5,6})$")


def normalise_part(value) -> str | None:
    m = PN.match(str(value).strip().upper())
    return f"SLS-{m.group(1)}" if m else None


def parse_date(s: pd.Series) -> pd.Series:
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    fr = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    return iso.fillna(fr)


def clean_orders(raw: pd.DataFrame, catalog: set[str]) -> dict:
    df = raw.copy()
    report = {"raw_lines": len(df)}
    dup = df.duplicated(keep="first")
    report["duplicates_removed"] = int(dup.sum())
    df = df[~dup]
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce")
    df["aog"] = df["aog"].astype(str).str.strip().str.lower().isin(["true", "1", "yes", "oui"])
    is_return = df["order_id"].str.startswith("RT") | (df["qty"] < 0)
    returns = df[is_return].copy()
    report["returns_separated"] = len(returns)
    df = df[~is_return].copy()
    df["part_clean"] = df["part"].map(normalise_part)
    df["date"] = parse_date(df["order_date"])
    reason = pd.Series("", index=df.index)
    reason[df["part_clean"].isna()] = "part number missing or unreadable"
    reason[(reason == "") & ~df["part_clean"].isin(catalog)] = "part number not in catalog"
    reason[(reason == "") & df["date"].isna()] = "unreadable date"
    reason[(reason == "") & (df["qty"].isna() | (df["qty"] == 0))] = "missing quantity"
    quarantine = df[reason != ""].assign(reason=reason[reason != ""])
    clean = df[reason == ""].copy()
    report["part_numbers_fixed"] = int((clean["part"] != clean["part_clean"]).sum())
    report["dates_fixed"] = int((~clean["order_date"].str.match(r"^\d{4}-\d{2}-\d{2}$")).sum())
    report["quarantined"] = len(quarantine)
    report["quarantine_reasons"] = quarantine["reason"].value_counts().to_dict()
    clean = clean.assign(part=clean["part_clean"], month=clean["date"].dt.strftime("%Y-%m"),
                         qty=clean["qty"].astype(int))[["order_id", "part", "customer", "date", "month", "qty", "aog"]]
    report["clean_lines"] = len(clean)
    return {"clean": clean.reset_index(drop=True), "quarantine": quarantine.reset_index(drop=True),
            "returns": returns.reset_index(drop=True), "report": report}


def reconcile(clean: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Compare the cleaned orders with the simulated truth (possible here because the data is simulated)."""
    lost = set(truth["order_id"]) - set(clean["order_id"])
    extra = set(clean["order_id"]) - set(truth["order_id"])
    return {"true_units": int(truth["qty"].sum()), "clean_units": int(clean["qty"].sum()),
            "units_recovered_pct": round(100 * clean["qty"].sum() / truth["qty"].sum(), 2),
            "true_lines_lost": len(lost), "unexpected_lines": len(extra)}
