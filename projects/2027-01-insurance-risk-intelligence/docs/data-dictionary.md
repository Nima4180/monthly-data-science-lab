# Fictional data dictionary and lineage

The project generates all records with NumPy and pandas from seed 20270101. No external dataset or real claim records exist. Fictional transaction dates span January–December 2025, 1,200 base records/month. Exact duplicates (115) and ingestion faults (180) are added deliberately. Code specifies simulator mechanisms and parameters; use `src.simulator.generate()` to recreate them. Labels are stochastic, not real fraud. The prevalence is intentionally elevated and does not represent an insurance population.

| Column | Domain/unit | Use |
|---|---|---|
| claim_id | Unique synthetic record key (SYN-*) | Deduplication/tie-break; excluded from model |
| submitted_at, month | Fictional YYYY-MM-DD and calendar month | Chronological split; excluded from model |
| provider_id | Synthetic provider group (SIM-P*) | Bootstrap clusters; excluded from model |
| channel | portal, batch, manual | Audit subgroup; excluded from model |
| amount | Positive currency-like units, not real CAD or USD | log1p transformed for classification |
| service_units | Positive event count | Feature |
| submission_lag | Nonnegative delay-like count | Feature |
| prior_claims_30d | Simulated prior-event count | Feature; generated directly, not computed from later data |
| prior_corrections | Simulated prior-correction count | Feature |
| document_gaps | Fictional count 0–3 | Feature |
| simulated_irregularity | Generated binary outcome | Training and retrospective evaluation only |
| log_amount | log1p(amount) after checks | Feature |

A latent random factor and a provider-level random effect introduce correlations; the stochastic label mechanism depends on a combination of event features and noise. Months 11–12 change some feature distributions, channel mixture, base rate, and weights of label associations. No claim-level rows are published. Aggregate result CSVs and the generator are reproducible, and no proprietary company information is used.

The SQLite query removes exact duplicates, rejects conflicting claim identities and rows violating the expected synthetic event contract. It reconciles input/eligible counts in summary.json. A real ingestion pipeline requires schema validation for data types and date semantics as well as a governed rule to handle changes to event records; this study uses a controlled generator.
