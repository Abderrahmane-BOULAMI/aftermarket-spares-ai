# Rebuilding the pipeline as a Dataiku flow

Each step of the Python pipeline maps to a standard Dataiku recipe, so the project can be moved into
Dataiku without changing its logic. The datasets can be connected to the S3 lake directly.

| Python step | Dataiku | Notes |
|---|---|---|
| bronze tables | S3 datasets on `bronze/` | read as text, no schema inference on raw orders |
| `quality.clean_orders` | Prepare recipe | regex on part numbers, two date formats, filter on returns, flag for quarantine |
| quarantine and returns | Split recipe | one output per reason, kept for review |
| `features.build_gold` | Window recipe (lags, rolling means) + Join with flight plan and stock | partitioned by month |
| train / test split | Split recipe on `month` | train up to 2024-12, test after, never random |
| `models.train_risk` | Visual ML, binary classification (LightGBM) | metric: average precision, not accuracy (3% positives) |
| `models.train_forecast` | Visual ML, regression (Tweedie) | compare with the 12-month moving average |
| risk list | Score recipe + Top N | published to a dashboard for the planners |

The comparison with simple rules (`rule_flag`, moving averages) should stay in the flow: a model is only
kept if it beats the rule the planners already use.
