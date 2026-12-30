# AeroFlow AI

A local airport operations research prototype for BOM, COK, BLR, DEL and HYD. Explore how weather, demand and resource constraints change simulated departure queues. All records and operating assumptions are synthetic. Never use these forecasts for actual dispatch.

## Windows PowerShell

Run from this directory. Regenerate the data and models locally before starting the server. Only load trusted joblib files.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
$env:OMP_NUM_THREADS="1"
.venv\Scripts\python train.py
.venv\Scripts\python -m unittest
.venv\Scripts\python -m uvicorn app:app
```

Open http://127.0.0.1:8000 and use /docs for interactive API schemas. Docker alternative is `docker build -t aeroflow .` followed by `docker run --rm -p 127.0.0.1:8000:8000 aeroflow`.

## Technical report

```mermaid
flowchart TD
 A[Seeded rotations] --> B[Chronological splits]
 B --> C[Forecasts and isolation forest]
 B --> D[Evaluation and drift]
 A --> E[Gate matching and queues]
 A --> F[Aircraft rotation graph]
 C --> G[FastAPI]
 D --> G
 E --> G
 F --> G
 G --> H[Browser dashboard]
```

Seed 2720 generates 100 days with 40 aircraft and five legs per aircraft per day. Days 0–69 train the estimators, 70–84 select the lowest MAE among linear regression, random forests and histogram boosting, and 85–99 evaluate the selected model. Test errors averaged 4.50 minutes for departure, 6.23 minutes for arrival and 2.64 passengers per flight. See metrics.json for median baselines, permutation importance, logistic risk scores and standardized shifts in feature means. These scores describe recovery of the simulator rules. Inbound delay is assumed known. Hourly passenger totals aggregate per-flight forecasts. Extreme demand multipliers can exceed the training range.

The scenario engine uses 80 paired trials. Passenger groups enter a pooled security queue 90 minutes before departure. Aircraft use the earliest available gate and a runway with fixed slot spacing. The recommendation compares single-unit increases using the sum of mean wait and departure delay. The graph separately propagates extra rain delay along each aircraft chain after absorbing spare turnaround time. These are hypothetical effects under assumptions, without causal identification.

Gate allocation independently matches each half-hour inbound bank using SciPy linear assignment. Each gate can accept one new arrival per bank. Cost is wait plus twice the zero-based gate index, or 90 points for a remote stand. Every fourth aircraft requires an odd-numbered gate. Occupancy lasts 45 minutes. Local matching can lose to greedy allocation over a full day.

## Scope

This CPU prototype uses pandas, scikit-learn, NumPy, SciPy and FastAPI. No third-party flight records are distributed. Live feeds, measured airport capacities, GNNs, causal estimation, CP-SAT scheduling, production monitoring and authentication remain outside this version. Keep the service local.
