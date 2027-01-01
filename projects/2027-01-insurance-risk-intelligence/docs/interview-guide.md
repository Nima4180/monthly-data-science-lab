# Interview briefing — independent insurance analytics case study

## Why it is relevant

Recent Manulife/John Hancock role descriptions reviewed January 1, 2027:

- [Associate Data Scientist — Long-Term Care AI, JR26110981](https://manulife.wd3.myworkdayjobs.com/id-ID/MFCJH_Jobs/job/Boston-Massachusetts/Associate-Data-Scientist_JR26110981), November 2026 posting; the retrieved listing showed a December 9, 2026 closing date. Treat it as historical evidence of role expectations, not an active vacancy.
- [Data Scientist — Underwriting & Product AI, JR26120273](https://careers.manulife.com/ca/fr/job/JR26120273/Data-Scientist), posted December 7, 2026. Consult the live careers page to confirm availability.

| Role-relevant capability | Portfolio evidence |
|---|---|
| Python, SQL, data quality | Simulator, SQLite contract, duplicate and invalid-row tests |
| Classification/anomaly detection | Logistic, boosting, isolation forest and rules compared under equal review budget |
| Model risk & performance monitoring | Fixed policy, forward holdout, shifted stress, PSI, Brier, reliability plots, audit by channel |
| Communication and responsible AI | Summary chart, short business interpretation, model card and explicit limitations |
| ML lifecycle and engineering | Pinned requirements, test workflow, optional verified local MLflow logging, Docker recipe, aggregate batch demo |

The study does not demonstrate actual Azure/Databricks experience, actual insurance experience, or generative AI. Those are separate development targets; the next RAG project will address some of the GenAI skills.

## Explain the decisions, not just the numbers

1. **Why average precision rather than accuracy?** The goal is prioritizing positives with limited review capacity. Accuracy could be high by predicting negatives; AP measures precision-recall ranking and its baseline depends on prevalence.
2. **Why chronological holdout?** Random splits can conceal changes over time; later records must not select the model or threshold. Known fictional providers recur, so this is not a test of unseen providers.
3. **Why logistic instead of boosting?** It had higher validation AP in this experiment. Model choice was frozen before holdout. Simplicity is a benefit, not evidence one model always wins.
4. **What does 146 vs 115 mean?** At 236 simulated review slots, the selected model captured 31 additional generated positives and 31 fewer false alerts than the baseline. This is not monetary savings or real fraud prevented.
5. **Why did the frozen threshold fail under stress?** More shifted records exceeded the cutoff—21.4% rather than the intended ~10%. Precision declined and false positives increased. Ranking AP did not decline because prevalence and distributions changed.
6. **What is the limitation of the data?** Labels are generated from hypothesized features. This validates methodological implementation, not predictive ability on real insurance claims. Real workflows involve delayed/missing labels and human judgments.
7. **How would you investigate disparities?** Start with the operational channel audit and uncertainty; inspect data quality and proxy relationships. Do not claim demographic fairness in the absence of suitable governed data.
8. **Why use model monitoring rather than automatically retrain?** Drift is diagnostic, not proof of a model failure or a new optimal policy. Validate any change and involve appropriate reviewers.
9. **How would you scale the design?** A conceptual production architecture could use an Azure storage zone for governed events, a Databricks job for feature validation and batch scoring, MLflow-managed experiments/registry, an aggregate BI dashboard and human review routing. This is a design discussion only; this project was run locally.

## Practice before interviews

Re-run the study, inspect the CSVs, explain confusion matrices and AP, change the seed as a separate sensitivity experiment, and try a revised review capacity without using holdout for model selection. Describe your own work and AI-assisted development truthfully. Do not claim you worked for Manulife, handled real claims, or deployed on Azure.
