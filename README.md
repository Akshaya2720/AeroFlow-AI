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

## Research console

Open [the console](http://127.0.0.1:8000/lab) after starting the server. The app includes precomputed research results. A hash check flags mismatched training data. Run training before starting the app, including after pulling changes. Use Docker Compose with `docker compose up --build` for a local-only service.

![Research console on synthetic data](console.png)

### Rebuild the experiments

Use Python 3.12 or 3.11 with the virtual environment above. Install the CPU wheel first on CPU-only systems.

```powershell
.venv\Scripts\python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r advanced.txt
.venv\Scripts\python research.py
.venv\Scripts\python horizons.py
.venv\Scripts\python -m unittest
```

For optional tracking set MLFLOW_TRACKING_URI to an existing tracking server before research.py. For DVC install dvc in the project environment, run dvc init in a fresh Git checkout and dvc repro. The ledger and reports remain Git-tracked. The pipeline is supplied as configuration. Docker, DVC and external tracking require separate integration checks.

### Experiments and limits

| Experiment | Synthetic holdout result |
|---|---:|
| Optuna-tuned XGBoost departure MAE | 4.495 min |
| CatBoost departure MAE | 4.503 min |
| Nominal 90% quantile interval coverage | 89.7% |
| Independent neural classifier average precision | 0.799 |
| One-hop GraphSAGE average precision | 0.830 |
| Local graph attention average precision | 0.830 |

Optuna compares 12 trials on the validation block. SHAP summarizes 500 test rows. The graph models omit inbound delay and use directed edges from each previous leg within the same synthetic aircraft day. GraphSAGE concatenates local and predecessor features. Attention weights self and predecessor messages. Risk scores are uncalibrated. NetworkX computes traffic-weighted airport PageRank separately. Differences between close scores have no significance guarantee.

Passenger totals use 30-minute bins. Forecast origins advance by one day at 06:00 on days 70–93. The console compares last week, eight-week mean, SARIMA, lagged XGBoost and LSTM. Neural and tree parameters use only completed target windows. SARIMA updates its state as outcomes arrive. The displayed future totals use the eight-week mean. Intervals are empirical residual quantiles from overlapping origins, with limited coverage evidence.

The adjusted rain slope is 1.52 minutes per mm (day-clustered 95% interval 1.49–1.55). Independence comes from synthetic assignment. No real-world causal claim follows. Monitoring compares simulated day 99 against training means. Its alert cutoffs are illustrative.

The research gate solver uses CP-SAT with optional intervals, per-flight turn times, closure and aircraft restrictions, a 60-minute wait limit and remote fallback. The solver reports its bound and status. The original dashboard uses a different cost model and fixed occupancy. The SimPy twin processes flight groups through security, gates and runway resources. A gate is held through runway service. Resource comparisons reuse random seeds. The range is across simulated trials, not a statistical confidence interval.

### Data and deployment boundaries

[Open-Meteo](https://open-meteo.com/) and [OpenSky](https://opensky-network.org/) are opt-in snapshots when the weather view opens. Check provider terms before reuse. Five-minute cache with stale and unavailable states. OpenSky may restrict anonymous requests. No external observations train the models. The app is unauthenticated and intended for local research. Never expose it directly to public traffic or use it for dispatch.

Remaining scope includes real flight validation, additional historical connectors, terminal-specific gate constraints, Temporal Fusion Transformer, managed monitoring and hosted deployment.
