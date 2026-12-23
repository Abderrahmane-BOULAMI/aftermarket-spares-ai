import boto3
import numpy as np
import pandas as pd
import pytest
from moto import mock_aws

from spares.features import FEATURES, build_gold
from spares.generate import build_world
from spares.models import rule_flag, split
from spares.pipeline import run
from spares.quality import clean_orders, normalise_part, reconcile
from spares.store import LocalStore, S3Store, read_table, write_table


@pytest.fixture(scope="module")
def world():
    return build_world(seed=11, n_parts=60)


def test_part_numbers_normalised():
    assert normalise_part("sls 12345") == "SLS-12345"
    assert normalise_part("12345") == "SLS-12345"
    assert normalise_part(" SLS-12345 ") == "SLS-12345"
    assert normalise_part("") is None and normalise_part("ABC") is None


def test_cleaning_recovers_every_readable_line(world):
    r = clean_orders(world.raw_orders, set(world.parts["part"]))
    rec = reconcile(r["clean"], world.orders_true)
    assert rec["unexpected_lines"] == 0
    assert rec["true_lines_lost"] == r["report"]["quarantined"]
    assert not r["clean"]["order_id"].duplicated().any()
    assert (r["clean"]["qty"] > 0).all()


def test_partitioned_roundtrip(tmp_path):
    df = pd.DataFrame({"month": ["2024-01", "2024-01", "2024-02"], "x": [1, 2, 3]})
    store = LocalStore(tmp_path)
    assert write_table(store, "silver", "t", df, partition_by_month="month") == 2
    back = read_table(store, "silver", "t").sort_values("x").reset_index(drop=True)
    pd.testing.assert_frame_equal(back[["month", "x"]], df)


def test_no_future_information_in_features(world):
    r = clean_orders(world.raw_orders, set(world.parts["part"]))
    g = build_gold(r["clean"], world.stock, world.parts, world.landings, world.plan)
    p = g[g.part == g.part.iloc[0]].sort_values("month")
    demand = r["clean"][r["clean"].part == p.part.iloc[0]].groupby("month")["qty"].sum()
    for _, row in p.head(5).iterrows():
        nxt = pd.Period(row.month, "M") + 1
        assert row.demand_next == demand.get(str(nxt), 0)
        assert row.d_last == demand.get(row.month, 0)
    assert set(FEATURES) <= set(g.columns)


def test_rule_flags_low_stock():
    df = pd.DataFrame({"available_next": [0, 5], "avg3": [1.0, 1.0]})
    assert rule_flag(df).tolist() == [True, False]


def test_split_is_by_time(world):
    r = clean_orders(world.raw_orders, set(world.parts["part"]))
    g = build_gold(r["clean"], world.stock, world.parts, world.landings, world.plan)
    tr, te = split(g)
    assert tr["month"].max() < te["month"].min()


@mock_aws
def test_same_results_on_s3_and_local(tmp_path):
    boto3.client("s3", region_name="eu-west-1").create_bucket(
        Bucket="spares-lake", CreateBucketConfiguration={"LocationConstraint": "eu-west-1"})
    s3 = S3Store("spares-lake", boto3.client("s3", region_name="eu-west-1"))
    a = run(s3, seed=3, out_dir=None)
    b = run(LocalStore(tmp_path), seed=3, out_dir=None)
    assert a["risk"]["pr_auc_model"] == b["risk"]["pr_auc_model"]
    assert a["data_quality"] == b["data_quality"]
    assert len(s3.keys("silver/orders/")) == len(LocalStore(tmp_path).keys("silver/orders/"))


def test_model_beats_coverage_ranking():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        s = run(LocalStore(d), seed=7, out_dir=None)
    b = s["risk"]["budgets"][50]
    assert b["model_caught"] > b["coverage_caught"]
    assert s["risk"]["pr_auc_model"] > s["risk"]["pr_auc_coverage"]
