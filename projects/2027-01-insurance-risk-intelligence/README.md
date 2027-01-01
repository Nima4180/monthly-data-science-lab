# Insurance Risk Intelligence
### Measuring the reliability of an insurance claims review queue under distribution shift

**Python · SQL · classification · anomaly detection · model risk management · MLflow**

> Independent, AI-assisted portfolio study. All claims, providers, event attributes and labels are generated fiction. This project is not affiliated with Manulife or John Hancock and does not make actual fraud, coverage, underwriting or eligibility decisions.

## Executive summary

A fictional claims team has limited analyst-review capacity. Can a model rank potentially irregular events better than a simple rule-based approach, and how does its review workload change under shifted conditions?

![Six-panel benchmark and model monitoring dashboard based on generated study outputs](reports/dashboard.png)

The validation-selected **logistic regression** model achieved **0.521 average precision** on a chronological holdout, compared with **0.356** for fixed rules and a prevalence baseline of **0.164**. At a common review capacity of 236 fictional events, it found **146 simulated irregularities vs. 115** for the rules, with 90 rather than 121 false alerts.

The more important governance finding: a threshold selected to review approximately 10% of validation events reviewed **21.4%** of the shifted stress batch. Its Brier score worsened from 0.107 to 0.155. This indicates a workload/reliability issue; apparent ranking performance alone would not reveal it.

## 1. Data and evaluation design

The original seed-controlled simulator creates operational-style records across 12 fictional months in 2025, with stochastic class labels, overlapping classes, latent provider variation and an explicit stress scenario. There is no external or private dataset. The source distribution is deliberately enriched for simulated irregularities to support the demonstration; the prevalence and feature mechanisms are not estimates of real insurance fraud.

- Raw rows: 14,515; 115 exact duplicates removed; 180 invalid/conflicting rows excluded by SQLite checks; 14,220 eligible.
- No real personal information, demographics, health information, claimant identifiers or customer histories. Synthetic provider IDs are used for clustered uncertainty only, and not as features.
- Six submission-time numerical features only; no future investigation outcomes, identifiers, dates or submission channel are model inputs.
- Data generator embeds hypothesized associations with the target, so the estimates test the evaluation pipeline and simulated assumptions, **not real-world generalization**.

| Partition | Months (simulated) | Eligible | Positive | Purpose |
|---|---|---:|---:|---|
| Training | Jan–Jun | 7,105 | 1,147 | Fit models |
| Validation | Jul–Aug | 2,374 | 389 | Select probability model, freeze threshold |
| Holdout | Sep–Oct | 2,368 | 389 | Independent chronological evaluation |
| Stress | Nov–Dec | 2,373 | 574 | Simulated covariate and concept shift |

The same fictional providers may appear across months, approximating continued observations from known providers; this is not a cold-start evaluation. Claim IDs are disjoint across partitions. A separate clustered bootstrap quantifies uncertainty conditional on this simulated sample.

```mermaid
flowchart LR
  A[Seeded fictional claims] --> B[SQLite contract checks]
  B --> C[Chronological partitions]
  C --> D[Train four benchmarks]
  D --> E[Select probability model on validation]
  E --> F[Untouched holdout]
  E --> G[Shifted stress batch]
  F --> H[Ranking and calibration]
  G --> H
  H --> I[Workload, drift, channel audit, dashboard]
  I --> J[Human review discussion only]
```

## 2. Measured holdout results

| Approach | Validation AP | Holdout AP | Precision at budget | Recall at budget | Simulated positives found | False alerts |
|---|---:|---:|---:|---:|---:|---:|
| Fixed rules | .373 | .356 | 48.7% | 29.6% | 115 | 121 |
| Isolation forest | .357 | .370 | 44.1% | 26.7% | 104 | 132 |
| **Logistic regression (selected)** | **.498** | **.521** | **61.9%** | **37.5%** | **146** | **90** |
| Histogram gradient boosting | .482 | .501 | 56.8% | 34.4% | 134 | 102 |

- All methods receive exactly floor(10% × N) review slots for the retrospective ranking comparison; ties break by fictional claim ID. Average precision (AP) summarizes precision-recall; it is not accuracy. A constant-score ranking has AP equal to prevalence.
- Fit isolation forest on all training features without labels; compare it to the two supervised classifiers and a fixed, illustrative rule score. Choose **only between the probability classifiers** by validation AP because the frozen-threshold analysis also requires probability scores.
- The AP difference vs. rules was +0.165; provider-cluster percentile bootstrap interval [0.135, 0.197] (200 replicates, fixed fitted models). This describes simulation sample uncertainty, not uncertainty about future real claims or model refitting.
- Validation permutation importance ranked document gaps and prior corrections highest; these reflect the simulator design and are not causal factors or individual explanations.

## 3. Model risk monitoring: the value beyond ranking

A fixed score cutoff of approximately 0.3806 (validation's 90th percentile) is reused unchanged.

| Partition | Review queue rate | Precision | Recall | False-positive rate | Brier score |
|---|---:|---:|---:|---:|---:|
| Validation | 10.0% | 59.7% | 36.5% | 4.8% | .110 |
| Holdout | 10.1% | 61.3% | 37.5% | 4.6% | .107 |
| Stress | 21.4% | 51.8% | 45.8% | 13.6% | .155 |

- The shifted batch has changes in amount, submission lag, event volume, channel mix and label mechanism. Its prevalence is 24.2%, vs. 16.4% in holdout; AP comparisons across those populations should not be interpreted as a pure model-quality change.
- Population stability index (PSI) compares smoothed reference-training bin distributions. Stress PSI: submission lag .386, prior claim count .263, log amount .255 and model score .244. These are descriptive within the simulation, not universal regulatory thresholds.
- Calibration reliability plots show observed rate vs. mean predicted probability in fixed 0.1-width bins. Some bins contain few rows; CSV includes sample counts. Neither classifier was explicitly recalibrated.
- Channel audit: under the stress cutoff, false-positive rate varies from 12.5% for batch to 17.2% for manual submissions. Channel is a fictional operational context, not a protected attribute. No demographic fairness conclusion is possible; variation may reflect the simulated association of channel and data quality.
- Recommendation **within this educational scenario only**: investigate input quality and calibration, compare capacity-constrained ranking against the frozen threshold and revisit the policy with validated evidence; never interpret a score as a fraud finding or automatically deny a claim.

## 4. Reproduce locally

Python 3.12; tested with pinned core dependencies. No network access or dataset download is needed after installation.

```bash
cd projects/2027-01-insurance-risk-intelligence
python -m venv .venv
# Unix/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m src.study --out reports
python -m unittest discover -s tests -v
python -m src.batch_demo --share 0.10
```

Optional experiment logging was also exercised locally with MLflow Skinny 3.8.1. This uses a new local file store; it intentionally never uploads data or authenticates to any cloud workspace. MLflow 3.x deprecates file stores; a managed database-backed store would be preferable in a real environment.

```bash
python -m pip install -r requirements-mlflow.txt
MLFLOW_ALLOW_FILE_STORE=true python -m src.study --mlflow-uri "file:$(pwd)/mlruns"
```

On PowerShell, set `$env:MLFLOW_ALLOW_FILE_STORE="true"` first and pass an absolute file URI. The default run requires no MLflow. The optional path logs experiment parameters, actual AP metrics, tables, and the dashboard. Do not commit local MLflow artifacts.

Optional Docker reproduction (Dockerfile supplied; see test record for execution status):

```bash
docker build -t fictional-claims-study .
docker run --rm -v "$(pwd)/reports:/study/reports" fictional-claims-study
```

The batch demo retrains on fictional data and prints aggregate queue capacity only; it accepts no external claim inputs and does not create per-claim decisions.

## 5. Files and further reading

| Path | Purpose |
|---|---|
| `src/simulator.py` | Deterministic synthetic data generator with explicit stress scenario |
| `sql/clean_claims.sql` | SQLite contract, exact deduplication, conflicting-ID and invalid-record rejection |
| `src/study.py` | Train, compare, select, evaluate and quantify uncertainty |
| `src/dashboard.py` | Render six-panel evaluation dashboard from actual calculations |
| `src/tracking.py` | Optional local MLflow experiment logging |
| `src/batch_demo.py` | Educational batch workload simulation |
| `reports/` | Actual aggregate metrics, audits, chart, summary and test evidence |
| `docs/model-card.md` | Intended use, limitations and governance |
| `docs/data-dictionary.md` | Field definitions and generator mechanisms |
| `docs/interview-guide.md` | Role-relevant skills, questions and architecture trade-offs |
| `tests/` | Data contract, split, metrics and end-to-end unit checks |

Reference for monitoring emphasis: [NIST AI Risk Management Framework 1.0](https://doi.org/10.6028/NIST.AI.100-1), particularly its measurement and risk documentation guidance. This project is not a certification of compliance with any framework.

AI-assisted portfolio work. Review the source, reproduce the results, and discuss the limitations independently before presenting it in an interview.
