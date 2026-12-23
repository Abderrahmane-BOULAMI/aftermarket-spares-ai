# Aftermarket spares AI: stockout risk for landing-gear spare parts

[![tests](https://github.com/Abderrahmane-BOULAMI/aftermarket-spares-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/Abderrahmane-BOULAMI/aftermarket-spares-ai/actions/workflows/tests.yml)

A customer support team that sells landing-gear spares (wheels, brake heat stacks, servo valves, actuators...)
has two questions every month: **which parts will run out next month, and how much will customers order?**
This project builds the whole chain a data team needs to answer them: a data lake on an S3 layout, the cleaning
of a messy order export, a gold table per part and month, a stockout risk model and a demand forecast, each
compared with the simple rule the planners already use, and a dashboard with a user guide in French.

> **All data is simulated.** No real customer, fleet or Safran data is used. The simulation gives a known
> ground truth, so every step (cleaning, risk, forecast) can be checked against it.

![Fleet, demand and stockouts](results/figures/fig1_fleet_demand_stockouts.png)

## The simulated world

- **Fleet**: 4 segments (single-aisle, wide-body, regional, business jets), about 900 aircraft at the start, 8
  customers, monthly landings with summer seasonality, a two-year recovery from 55% to 100% utilisation and one
  customer grounding part of its fleet for three months in 2024. Customers share their flight plan one month
  ahead, with a 5% planning error.
- **Parts**: 320 references in 8 families. Demand comes from removals per landing (wear parts) and random
  failures, ordered in lines of one to a few units, 10% to 40% of them AOG (aircraft on ground).
- **Stock**: a classic order-up-to policy on the last 12 months of demand (z = 1.28), lead times of 1 to 9
  months, 15% of supplier deliveries late. Over 72 months (July 2020 to June 2026), about 4% of part-months end with
  demand not served.
- **Order export**: 46,098 raw lines with the defects of a real ERP export: duplicates, three part number formats,
  two date formats, missing part numbers, returns mixed with orders.

## Findings

1. **The cleaning recovers 99.5% of the units.** 895 duplicates removed, 13,426 part numbers and 11,189 dates
   fixed, 448 returns set apart, 224 lines quarantined with their reason (missing part number). Checked against
   the truth: no line invented, and the only lines lost are the quarantined ones.

   ![Data quality](results/figures/fig4_data_quality.png)

2. **The risk model puts the real risks at the top of the list.** On the 17 test months (2025-01 to 2026-05, never
   seen in training), 165 part-months ran out of stock out of 5,440 (3%). With a budget of 50 alerts, the model
   catches **43 stockouts, against 25** when the parts with the lowest stock coverage are checked first. Average
   precision is 0.69 against 0.44. Five other simulated worlds give the same picture (40 to 46 against 28 to 31,
   [`results/robustness.json`](results/robustness.json)).

   ![Risk ranking](results/figures/fig2_risk_ranking.png)

3. **With as many alerts as the planner's rule, the model does not do better.** The rule ("next month's stock does
   not cover the last 3 months' average") raises 261 alerts and catches 124 stockouts; the model's top 261 catch
   126. The model's value is the ranking when the team cannot check everything, not a better yes/no. The most
   useful features are stock coverage, open orders and the flight plan ratio.

4. **For next month's demand per part, the simplest forecast wins.** The 12-month average scaled by the customers'
   flight plan has a WAPE of 35.1%, LightGBM 35.5%, the plain 12-month average 35.6%, the 3-month average 38.8%.
   At part level, monthly demand is mostly random: a machine learning model is not worth its maintenance here.
   The flight plan is the information that matters, and it is used in both models.

   ![Forecast](results/figures/fig3_forecast.png)

## Cloud and Dataiku

- **S3**: [`spares/store.py`](spares/store.py) writes the same tables to a local folder or to an S3 bucket
  (boto3), as Parquet partitioned by `year=/month=`. The tests run the whole pipeline on a mocked bucket (moto)
  and check that the results are identical to the local run. [`aws/athena_tables.sql`](aws/athena_tables.sql)
  declares the tables for Glue and Athena, [`aws/S3_LAYOUT.md`](aws/S3_LAYOUT.md) describes the layers and the
  IAM rights needed. No real AWS account is used in this repository.
- **Dataiku**: [`dataiku/FLOW.md`](dataiku/FLOW.md) maps each step to a Dataiku recipe (Prepare, Split, Window,
  Join, Visual ML, Score), so the flow can be rebuilt there with the same checks.

## Run it

```bash
pip install -r requirements.txt
python -m spares                     # whole pipeline on a local lake in ./lake (about 15 seconds)
python -m spares --s3 my-bucket      # same on S3 (needs AWS credentials)
python experiments/plot_results.py   # figures
python experiments/robustness.py     # five other simulated worlds
pytest -q                            # 8 tests, including the run on mocked S3
streamlit run app/dashboard.py       # dashboard for the planners (in French)
```

The dashboard shows the parts at risk next month with the three reasons behind each score, the model's
performance against the current rule, the data quality report and the forecast comparison. The user guide is in
[`docs/GUIDE_UTILISATEUR.md`](docs/GUIDE_UTILISATEUR.md).

## Structure

```
spares/
  generate.py   simulated fleet, parts, orders, stock and the raw export with defects
  quality.py    cleaning rules, quarantine, reconciliation with the truth
  store.py      local or S3 storage, Parquet partitioned by month
  features.py   gold table: one row per part and month, no look-ahead
  models.py     stockout risk (LightGBM classifier) and demand forecast, with the rules they must beat
  pipeline.py   bronze, silver, gold, models and the risk list
aws/            Athena declarations and S3 layout
dataiku/        the same flow as Dataiku recipes
app/            Streamlit dashboard
docs/           user guide for the planners
```

## Limits

The world is simulated: real removal rates, lead times and customer behaviour would change the numbers. The risk
model is trained on one stock policy; if the policy changes, it must be retrained. New parts without history are
left to the planners.
