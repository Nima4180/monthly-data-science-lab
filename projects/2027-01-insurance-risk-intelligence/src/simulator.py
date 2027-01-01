"""Deterministic fictional claims; no real people, claims or organizations."""
from __future__ import annotations
import numpy as np
import pandas as pd

FEATURES = ["log_amount", "service_units", "submission_lag", "prior_claims_30d",
            "prior_corrections", "document_gaps"]
TARGET = "simulated_irregularity"
SEED = 20270101

def generate(seed=SEED, per_month=1200):
    rng = np.random.default_rng(seed)
    blocks = []
    provider_effect = rng.normal(0, .35, 180)
    for month in range(1, 13):
        n = per_month
        stress = month >= 11
        provider = rng.integers(0, len(provider_effect), n)
        channel = rng.choice(["portal","batch","manual"], n, p=[.55,.30,.15] if not stress else [.40,.40,.20])
        latent = rng.normal(0,1,n) + provider_effect[provider]
        # These are fictional event attributes available at submission, not histories reconstructed from future data.
        units = rng.poisson(np.exp(1.25 + .18 * latent))+1
        amount = np.exp(4.3 + .20 * units + .28 * latent + rng.normal(0,.65,n) + (.40 if stress else 0))
        amount = np.round(np.clip(amount, 10, 8000), 2)
        lag = rng.poisson(np.exp(1.6 + .25*latent + .22*(channel=="manual") + (.30 if stress else 0)))
        volume = rng.poisson(np.exp(1.9 + .28*latent + (.22 if stress else 0)))
        corrections = rng.poisson(np.exp(-1.3 + .40*latent + .35*(channel=="manual")))
        gaps = rng.binomial(3, 1/(1+np.exp(-(-2.3 + .5*latent + .45*(channel=="manual")))))
        # Stochastic labels, overlapping classes and an explicit concept shift.
        logit = (-3.8 + (.65 if stress else 0) + .34*latent
                 + (.20 if stress else .37)*np.log1p(amount/120)
                 + .12*(units-4) + .055*lag + .075*volume
                 + (.22 if stress else .72)*corrections + .68*gaps
                 + .35*(gaps>=2)*(corrections>=1) + rng.normal(0,.35,n))
        y = rng.binomial(1, 1/(1+np.exp(-logit)))
        d = pd.to_datetime({"year":np.full(n,2025),"month":np.full(n,month),"day":rng.integers(1,29,n)})
        blocks.append(pd.DataFrame(dict(
            claim_id=[f"SYN-{month:02d}-{i:05d}" for i in range(n)],
            submitted_at=d.dt.strftime("%Y-%m-%d"), month=month,
            provider_id=[f"SIM-P{i:03d}" for i in provider],
            channel=channel, amount=amount, service_units=units,
            submission_lag=lag, prior_claims_30d=volume, prior_corrections=corrections,
            document_gaps=gaps, simulated_irregularity=y)))
    raw = pd.concat(blocks, ignore_index=True)
    # Deliberate ingestion faults for the SQL quality exercise. Exact duplicates only.
    invalid = rng.choice(len(raw), size=int(len(raw)*.0125), replace=False)
    raw.loc[invalid[:len(invalid)//2], "amount"] = -1
    raw.loc[invalid[len(invalid)//2:], "submission_lag"] = np.nan
    duplicates = raw.sample(frac=.008, random_state=seed)
    return pd.concat([raw, duplicates], ignore_index=True)
