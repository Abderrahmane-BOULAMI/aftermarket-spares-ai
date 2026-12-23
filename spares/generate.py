"""Simulated aftermarket data for landing-gear spares, with a known ground truth.

The simulation is the only source of data: no real customer data is used. Demand follows the
fleet's landings (wear parts) and random removals, orders arrive in lines of 1 to a few units,
stock follows a classic order-up-to policy driven by the last 12 months, and the raw order
export contains realistic defects so that the data quality step can be checked against the truth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MONTHS = pd.period_range("2020-07", "2026-06", freq="M")

# segment: landings per aircraft per month, aircraft at start, deliveries per month, summer peak
SEGMENTS = {
    "single_aisle": (140.0, 360, 3.5, 0.10),
    "wide_body": (55.0, 160, 1.2, 0.06),
    "regional": (170.0, 200, 0.0, 0.12),
    "business_jet": (30.0, 160, 1.4, 0.15),
}
# family: (removal probability per landing and position, positions per aircraft, lead time range, AOG share)
FAMILIES = {
    "wheel": (1 / 2600, 6, (2, 4), 0.25),
    "brake_heat_stack": (1 / 2100, 4, (3, 6), 0.35),
    "brake_housing": (1 / 9000, 4, (4, 7), 0.20),
    "servo_valve": (1 / 14000, 4, (5, 9), 0.30),
    "wheel_speed_sensor": (1 / 8000, 6, (2, 5), 0.30),
    "shock_absorber_kit": (1 / 12000, 3, (3, 6), 0.15),
    "retraction_actuator": (1 / 30000, 3, (6, 9), 0.40),
    "torque_link_bushing": (1 / 7000, 6, (1, 3), 0.10),
}
N_CUSTOMERS = 8


@dataclass
class World:
    landings: pd.DataFrame      # customer, segment, month, landings
    plan: pd.DataFrame          # segment, month, planned_landings (flight programmes shared by customers)
    parts: pd.DataFrame         # catalog
    orders_true: pd.DataFrame   # clean order lines (ground truth)
    stock: pd.DataFrame         # part, month, on_hand_end, backorder_end, arriving_next, ordered, unmet
    raw_orders: pd.DataFrame    # export with defects, as received


def _utilisation(rng: np.random.Generator) -> np.ndarray:
    """Fleet recovery from 55% to 100% over two years, plus one customer grounding in 2024."""
    t = np.arange(len(MONTHS))
    base = np.clip(0.55 + 0.45 * t / 24, None, 1.0)
    util = np.tile(base, (N_CUSTOMERS, 1)) * rng.normal(1.0, 0.03, (N_CUSTOMERS, len(MONTHS)))
    g0 = list(MONTHS).index(pd.Period("2024-03", "M"))
    util[2, g0:g0 + 3] *= 0.3
    return util


def simulate_landings(rng: np.random.Generator) -> pd.DataFrame:
    util = _utilisation(rng)
    share = rng.dirichlet(np.ones(N_CUSTOMERS) * 2, size=len(SEGMENTS))
    rows = []
    for s, (per_ac, n0, deliv, peak) in enumerate(SEGMENTS.values()):
        name = list(SEGMENTS)[s]
        for i, m in enumerate(MONTHS):
            fleet = n0 + deliv * i
            season = 1 + peak * np.cos(2 * np.pi * (m.month - 7) / 12)
            for c in range(N_CUSTOMERS):
                mean = fleet * share[s, c] * per_ac * season * util[c, i]
                rows.append((f"C{c + 1:02d}", name, str(m), max(0.0, rng.normal(mean, 0.02 * mean + 1))))
    df = pd.DataFrame(rows, columns=["customer", "segment", "month", "landings"])
    df["landings"] = df["landings"].round().astype(int)
    return df


def make_parts(rng: np.random.Generator, n_parts: int = 320) -> pd.DataFrame:
    segs, fams = list(SEGMENTS), list(FAMILIES)
    combos = [(s, f) for s in segs for f in fams]
    rows, pn = [], 10000
    per_combo = np.maximum(1, rng.multinomial(n_parts - len(combos), np.ones(len(combos)) / len(combos)) + 1)
    for (s, f), k in zip(combos, per_combo):
        shares = rng.dirichlet(np.ones(k) * 0.7)
        p, pos, (lt0, lt1), aog = FAMILIES[f]
        for sh in shares:
            pn += int(rng.integers(3, 40))
            rows.append(dict(part=f"SLS-{pn}", segment=s, family=f, fleet_share=float(sh),
                             rate_per_landing=p * pos * float(sh), lead_time=int(rng.integers(lt0, lt1 + 1)),
                             aog_share=aog, unit_cost=float(np.round(rng.lognormal(8, 1), -1))))
    return pd.DataFrame(rows)


def simulate_orders(rng, landings, parts) -> pd.DataFrame:
    lines = []
    seg_land = landings.groupby(["customer", "segment", "month"], as_index=False)["landings"].sum()
    for _, p in parts.iterrows():
        sub = seg_land[seg_land.segment == p.segment]
        lam = sub["landings"].to_numpy() * p.rate_per_landing
        units = rng.poisson(lam)
        for (cust, month), u in zip(sub[["customer", "month"]].itertuples(index=False), units):
            while u > 0:
                q = int(min(u, 1 + rng.poisson(0.6)))
                day = int(rng.integers(1, 29))
                lines.append((p.part, cust, f"{month}-{day:02d}", q, bool(rng.random() < p.aog_share)))
                u -= q
    df = pd.DataFrame(lines, columns=["part", "customer", "order_date", "qty", "aog"])
    df.insert(0, "order_id", [f"SO{i:07d}" for i in range(1, len(df) + 1)])
    return df


def simulate_stock(rng, parts, orders) -> pd.DataFrame:
    """Order-up-to policy on the last 12 months of demand, z = 1.28, with occasional supplier delays."""
    dem = (orders.assign(month=orders.order_date.str[:7]).groupby(["part", "month"])["qty"].sum()
           .unstack(fill_value=0).reindex(columns=[str(m) for m in MONTHS], fill_value=0))
    out = []
    for _, p in parts.iterrows():
        d = dem.loc[p.part].to_numpy() if p.part in dem.index else np.zeros(len(MONTHS))
        lt = p.lead_time
        first = max(d[:6].mean(), 0.2)
        on_hand, backorder = int(np.ceil(first * (lt + 1))), 0
        pipeline = {}
        for i in range(len(MONTHS)):
            on_hand += pipeline.pop(i, 0)
            served_bo = min(on_hand, backorder); on_hand -= served_bo; backorder -= served_bo
            served = min(on_hand, d[i]); on_hand -= served
            unmet = d[i] - served; backorder += unmet
            hist = d[max(0, i - 11):i + 1]
            f = max(hist.mean() if i >= 5 else first, 0.05)
            S = f * (lt + 1) + 1.28 * np.sqrt(f * (lt + 1))
            ip = on_hand + sum(pipeline.values()) - backorder
            q = int(max(0, np.ceil(S - ip)))
            if q:
                delay = lt + (int(rng.integers(1, 3)) if rng.random() < 0.15 else 0)
                pipeline[i + delay] = pipeline.get(i + delay, 0) + q
            out.append((p.part, str(MONTHS[i]), on_hand, backorder, pipeline.get(i + 1, 0),
                        sum(pipeline.values()), q, int(unmet), int(d[i])))
    return pd.DataFrame(out, columns=["part", "month", "on_hand_end", "backorder_end", "arriving_next",
                                      "on_order", "ordered", "unmet", "demand"])


def corrupt(rng, orders: pd.DataFrame) -> pd.DataFrame:
    """Defects seen in real ERP exports: duplicates, part number formats, date formats, missing keys, returns."""
    raw = orders.copy()
    raw["qty"] = raw["qty"].astype(object)
    n = len(raw)
    idx = rng.permutation(n)
    fmt = idx[: int(0.20 * n)]
    raw.loc[fmt, "part"] = raw.loc[fmt, "part"].str.replace("SLS-", "sls ", regex=False)
    bare = idx[int(0.20 * n): int(0.30 * n)]
    raw.loc[bare, "part"] = raw.loc[bare, "part"].str.replace("SLS-", "", regex=False)
    dates = idx[int(0.30 * n): int(0.55 * n)]
    raw.loc[dates, "order_date"] = pd.to_datetime(raw.loc[dates, "order_date"]).dt.strftime("%d/%m/%Y")
    miss = idx[int(0.55 * n): int(0.555 * n)]
    raw.loc[miss, "part"] = ""
    returns = raw.sample(frac=0.01, random_state=int(rng.integers(1e9))).copy()
    returns["qty"] = -returns["qty"].astype(int)
    returns["order_id"] = returns["order_id"].str.replace("SO", "RT", regex=False)
    dup = raw.sample(frac=0.02, random_state=int(rng.integers(1e9)))
    raw = pd.concat([raw, returns, dup], ignore_index=True)
    return raw.sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)


def flight_plan(rng, landings: pd.DataFrame) -> pd.DataFrame:
    """Flight programmes shared by customers a month ahead: the real landings with a 5% planning error."""
    seg = landings.groupby(["segment", "month"], as_index=False)["landings"].sum()
    seg["planned_landings"] = (seg["landings"] * rng.normal(1, 0.05, len(seg))).round().astype(int)
    return seg[["segment", "month", "planned_landings"]]


def build_world(seed: int = 7, n_parts: int = 320) -> World:
    rng = np.random.default_rng(seed)
    landings = simulate_landings(rng)
    parts = make_parts(rng, n_parts)
    orders = simulate_orders(rng, landings, parts)
    stock = simulate_stock(rng, parts, orders)
    return World(landings, flight_plan(rng, landings), parts, orders, stock, corrupt(rng, orders))
