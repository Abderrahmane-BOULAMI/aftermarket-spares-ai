# Lake layout on S3

```
s3://spares-lake/
  bronze/orders_raw/data.parquet          export as received, every column kept as text
  bronze/landings/ flight_plan/ stock_snapshots/ parts/
  silver/orders/year=YYYY/month=MM/data.parquet   cleaned order lines, one file per month
  silver/orders_quarantine/data.parquet           lines that could not be fixed, with the reason
  silver/returns/data.parquet                     returns, kept apart from demand
  gold/part_month/year=YYYY/month=MM/data.parquet one row per part and month: features and outcomes
  gold/risk_next_month/data.parquet               ranked risk list for the planners
```

The same code writes to a local folder (`LocalStore`) or to S3 (`S3Store`, boto3). The tests run the
whole pipeline against a mocked S3 bucket (moto) and check that the gold table is identical to the local
run. No real AWS account is used in this repository: to deploy, create the bucket, give the job an IAM
role with `s3:GetObject`, `s3:PutObject` and `s3:ListBucket` on it, run `python -m spares --s3 <bucket>`,
then declare the tables in Glue with `athena_tables.sql`.
