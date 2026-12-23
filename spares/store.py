"""Storage on an S3-style layout: a local folder for development, Amazon S3 in production.

Keys follow s3://<bucket>/<layer>/<table>/year=YYYY/month=MM/data.parquet so that the tables can be
declared in AWS Glue and queried with Athena (see aws/athena_tables.sql). Only the local store and a
mocked S3 (moto) are exercised in this repository; no real AWS account is used.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd


class LocalStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def put(self, key: str, data: bytes) -> None:
        p = self.root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def get(self, key: str) -> bytes:
        return (self.root / key).read_bytes()

    def keys(self, prefix: str) -> list[str]:
        base = self.root / prefix
        if not base.exists():
            return []
        return sorted(str(p.relative_to(self.root)).replace("\\", "/") for p in base.rglob("*") if p.is_file())


class S3Store:
    def __init__(self, bucket: str, client=None):
        import boto3
        self.bucket, self.s3 = bucket, client or boto3.client("s3")

    def put(self, key: str, data: bytes) -> None:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data)

    def get(self, key: str) -> bytes:
        return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def keys(self, prefix: str) -> list[str]:
        out, token = [], None
        while True:
            kw = {"Bucket": self.bucket, "Prefix": prefix, **({"ContinuationToken": token} if token else {})}
            resp = self.s3.list_objects_v2(**kw)
            out += [o["Key"] for o in resp.get("Contents", [])]
            if not resp.get("IsTruncated"):
                return sorted(out)
            token = resp["NextContinuationToken"]


def write_table(store, layer: str, table: str, df: pd.DataFrame, partition_by_month: str | None = None) -> int:
    """Write a table as Parquet, one file per month partition if a month column is given."""
    def to_bytes(frame):
        buf = io.BytesIO()
        frame.to_parquet(buf, index=False)
        return buf.getvalue()
    if partition_by_month is None:
        store.put(f"{layer}/{table}/data.parquet", to_bytes(df))
        return 1
    n = 0
    for month, part in df.groupby(partition_by_month):
        y, m = str(month)[:4], str(month)[5:7]
        store.put(f"{layer}/{table}/year={y}/month={m}/data.parquet", to_bytes(part.drop(columns=[partition_by_month])))
        n += 1
    return n


def read_table(store, layer: str, table: str) -> pd.DataFrame:
    keys = [k for k in store.keys(f"{layer}/{table}/") if k.endswith(".parquet")]
    frames = []
    for k in keys:
        df = pd.read_parquet(io.BytesIO(store.get(k)))
        if "/year=" in k:   # partition values live in the path, as in Hive / Glue
            y = k.split("/year=")[1][:4]
            m = k.split("/month=")[1][:2]
            df["month"] = f"{y}-{m}"
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
