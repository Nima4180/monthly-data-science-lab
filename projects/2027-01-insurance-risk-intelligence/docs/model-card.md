# Model card — synthetic insurance review ranking

**Version:** 0.1, January 2027. Independent AI-assisted portfolio experiment. No affiliation or production deployment.

## Intended and excluded use

The selected logistic classifier is a teaching example for ranking generated records under a fixed review budget. It is not trained or validated on real data. It must not be used to detect real fraud, determine eligibility or coverage, change underwriting/pricing, investigate actual individuals, or automate adverse decisions. The label is a Bernoulli outcome of a fictional generator, not verified fraud.

## Data and model

Six as-of operational features; a StandardScaler and logistic regression fitted only on Jan–Jun 2025 synthetic records. No direct provider identifier, claimant information, demographic variables, channel or outcome features. Select the probability model using Jul–Aug validation average precision. Contrast with fixed heuristics, isolation forest and histogram boosting on later holdout and stress periods.

Evaluation is temporal within a single fictional generator. Real claims may have delayed or selectively observed labels, changing review policy, missingness, clustering, complex service types and far lower prevalence. Real deployment would require independent validation, human oversight, valid data authority, safety/privacy review and governance approval, none of which are provided here.

## Performance and monitoring

Holdout AP 0.521, precision 61.9% at ten-percent budget (146 of 236 simulated selected events positive). 243 of 389 positive events remain unselected. Fixed threshold review workload grows from roughly 10% to 21.4% under the constructed stress scenario. False alert rate and Brier score worsen. For details see comparison, review_policy, drift and calibration CSVs. The provider bootstrap interval concerns one synthetic holdout and fixed model scores.

## Fairness and explainability

Submission channel is an operational subgroup, not a demographic group; compare precision, recall, false-positive rate and sample count but do not infer protected-class fairness. Proxy relationships could remain even after excluding sensitive features. Real fairness assessment would need lawful, appropriately governed data, clearly defined harm metrics, uncertainty and qualified review. Permutation importance reports association and cannot tell why an individual event is irregular. No personal data used or exported.

## Human oversight and escalation in this simulation

- A high score never establishes wrongdoing.
- A queue-rate change, worsening false alerts or unstable calibration prompts analysis rather than an automatic model update.
- Prefer capacity-constrained evaluation and document trade-offs. Evaluate new thresholds only against separate validation data and human workflow requirements.
- Review data quality, subgroup performance, calibration and delayed outcomes; record changes and test independent validation before proposing future experiments.

This is an educational analogue to portfolio-relevant model governance, not a real risk-management policy or formal NIST compliance assessment.
