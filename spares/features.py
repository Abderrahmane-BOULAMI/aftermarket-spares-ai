"""Gold table: one row per part and month, with what is known at the end of the month and the next month's outcome."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["on_hand_end", "backorder_end", "arriving_next", "on_order", "d_last", "avg3", "avg6", "avg12",
            "cv12", "zero_share12", "trend3_12", "plan_ratio", "expected_next", "coverage", "lead_time",
            "aog_share12", "months_since_stockout", "family_code", "segment_code"]


def build_gold(orders: pd.DataFrame, stock: pd.DataFrame, parts: pd.DataFrame, landings: pd.DataFrame,
               plan: pd.DataFrame) -> pd.DataFrame:
    months = sorted(stock["month"].unique())
    dem = (orders.groupby(["part", "month"])["qty"].sum().unstack(fill_value=0)
           .reindex(index=parts["part"], columns=months, fill_value=0))
    aog = (orders[orders["aog"]].groupby(["part", "month"])["qty"].sum().unstack(fill_value=0)
           .reindex(index=parts["part"], columns=months, fill_value=0))
    seg_land = landings.groupby(["segment", "month"])["landings"].sum().unstack().reindex(columns=months)
    seg_plan = plan.set_index(["segment", "month"])["planned_landings"].unstack().reindex(columns=months)
    st = stock.set_index(["part", "month"])
    fam = {f: i for i, f in enumerate(sorted(parts["family"].unique()))}
    seg = {s: i for i, s in enumerate(sorted(parts["segment"].unique()))}
    rows = []
    for p in parts.itertuples(index=False):
        d = dem.loc[p.part].to_numpy(dtype=float)
        a = aog.loc[p.part].to_numpy(dtype=float)
        land, pl = seg_land.loc[p.segment].to_numpy(dtype=float), seg_plan.loc[p.segment].to_numpy(dtype=float)
        s = st.loc[p.part].reindex(months)
        unmet = s["unmet"].to_numpy()
        last_so = -1
        for i in range(len(months) - 1):
            if unmet[i] > 0:
                last_so = i
            if i < 11:
                continue
            h3, h6, h12 = d[i - 2:i + 1], d[i - 5:i + 1], d[i - 11:i + 1]
            avg3, avg12 = h3.mean(), h12.mean()
            land12 = land[i - 11:i + 1].mean()
            plan_ratio = pl[i + 1] / land12 if land12 > 0 else 1.0
            avail = s["on_hand_end"].iat[i] + s["arriving_next"].iat[i] - s["backorder_end"].iat[i]
            rows.append(dict(
                part=p.part, month=months[i], segment=p.segment, family=p.family,
                on_hand_end=s["on_hand_end"].iat[i], backorder_end=s["backorder_end"].iat[i],
                arriving_next=s["arriving_next"].iat[i], on_order=s["on_order"].iat[i],
                d_last=d[i], avg3=avg3, avg6=h6.mean(), avg12=avg12,
                cv12=h12.std() / avg12 if avg12 > 0 else 0.0, zero_share12=float((h12 == 0).mean()),
                trend3_12=avg3 / avg12 if avg12 > 0 else 1.0, plan_ratio=plan_ratio,
                expected_next=avg12 * plan_ratio, coverage=avail / max(avg3, 0.1), lead_time=p.lead_time,
                aog_share12=a[i - 11:i + 1].sum() / h12.sum() if h12.sum() > 0 else 0.0,
                months_since_stockout=i - last_so if last_so >= 0 else 99,
                family_code=fam[p.family], segment_code=seg[p.segment],
                available_next=avail, stockout_next=int(unmet[i + 1] > 0), demand_next=d[i + 1]))
    return pd.DataFrame(rows)
