"""python -m spares [--s3 BUCKET]  runs the whole pipeline on a local lake (./lake) or on an S3 bucket."""
import argparse
import json

from .pipeline import run
from .store import LocalStore, S3Store

ap = argparse.ArgumentParser()
ap.add_argument("--s3", help="S3 bucket name (needs AWS credentials)")
ap.add_argument("--lake", default="lake", help="local lake folder")
a = ap.parse_args()
store = S3Store(a.s3) if a.s3 else LocalStore(a.lake)
print(json.dumps(run(store)["risk"]["model_same_alerts"], indent=2))
