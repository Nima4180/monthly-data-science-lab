"""Run the complete offline experiment with temporal split and fixed review policy."""
from __future__ import annotations
import argparse
import json
import platform
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .simulator import generate, FEATURES, TARGET, SEED

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["rules", "isolation_forest", "logistic", "gradient_boosting"]
CLASSIFIERS = ["logistic", "gradient_boosting"]

def clean(raw):
    with sqlite3.connect(":memory:") as con:
        raw.to_sql("raw_claims", con, index=False)
        con.executescript((ROOT/"sql/clean_claims.sql").read_text())
        counts = {}
        for key, name in [("raw","raw_claims"),("distinct","deduplicated"),("eligible","clean")]:
            counts[key] = int(con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
        counts["exact_duplicates"] = counts["raw"]-counts["distinct"]
        counts["excluded_invalid_or_conflicting"] = counts["distinct"]-counts["eligible"]
        df = pd.read_sql_query("SELECT * FROM clean ORDER BY submitted_at, claim_id", con)
    df["log_amount"] = np.log1p(df.amount)
    return df.drop(columns="invalid"), counts

def split(df):
    intervals = {"train":(1,6),"validation":(7,8),"holdout":(9,10),"stress":(11,12)}
    return {k: df[df.month.between(a,b)].reset_index(drop=True) for k,(a,b) in intervals.items()}

def rule_score(x):
    # Fixed illustrative domain-independent flags; not real insurer rules.
    return ((x.amount >= 400).astype(float)+(x.submission_lag >= 9)
            +(x.prior_corrections >= 1)+(x.document_gaps >= 1)).to_numpy()

def fit_models(train):
    x, y = train[FEATURES], train[TARGET]
    models = {
        "isolation_forest": IsolationForest(n_estimators=120, max_samples=512, random_state=SEED, n_jobs=1),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=SEED)),
        "gradient_boosting": HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
            learning_rate=.06, l2_regularization=2, min_samples_leaf=40, random_state=SEED, early_stopping=False)}
    models["isolation_forest"].fit(x)
    for key in CLASSIFIERS:
        models[key].fit(x,y)
    return models

def scores(models, df):
    x = df[FEATURES]
    return {"rules":rule_score(df),
            "isolation_forest":-models["isolation_forest"].score_samples(x),
            **{key:models[key].predict_proba(x)[:,1] for key in CLASSIFIERS}}

def top_budget(score, ids, share=.10):
    """Exactly floor(share*n) rows. Stable tie break by fictional claim ID."""
    n = len(score)
    order = np.lexsort((np.asarray(ids), -np.asarray(score)))
    mask = np.zeros(n, dtype=bool)
    mask[order[:int(n*share)]] = True
    return mask

def confusion(y, flagged):
    y, flagged = np.asarray(y,dtype=bool), np.asarray(flagged,dtype=bool)
    tp, fp, fn, tn = (int(np.sum(m)) for m in [y&flagged, ~y&flagged, y&~flagged, ~y&~flagged])
    return dict(tp=tp,fp=fp,fn=fn,tn=tn, flagged=int(flagged.sum()), 
        workload=float(flagged.mean()),precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),
        false_positive_rate=fp/max(fp+tn,1))

def psi(reference, current, bins=10):
    ref, cur = np.asarray(reference), np.asarray(current)
    edges = np.unique(np.quantile(ref, np.linspace(0,1,bins+1))[1:-1])
    edges = np.r_[-np.inf,edges,np.inf]
    p = np.histogram(ref,edges)[0]+.5
    q = np.histogram(cur,edges)[0]+.5
    p,q=p/p.sum(),q/q.sum()
    return float(((q-p)*np.log(q/p)).sum())

def cluster_bootstrap(df, chosen, baseline, replicates=200):
    """Provider-cluster bootstrap AP delta; repeated providers get full row weights."""
    y=df[TARGET].to_numpy()
    _, ix=np.unique(df.provider_id,return_inverse=True)
    n=ix.max()+1
    rng=np.random.default_rng(SEED)
    deltas=[]
    for _ in range(replicates):
        weights=np.bincount(rng.integers(0,n,n),minlength=n)[ix]
        if np.sum(weights*y) and np.sum(weights*(1-y)):
            deltas.append(average_precision_score(y,chosen,sample_weight=weights)-
                          average_precision_score(y,baseline,sample_weight=weights))
    return [float(t) for t in np.quantile(deltas,[.025,.975])]

def calibration(y,score,split_name):
    # Quantify reliability only for probability scores, not heuristic/anomaly ranks.
    bins=np.minimum((np.asarray(score)*10).astype(int),9)
    rows=[]
    for b in range(10):
        m=bins==b
        if m.any():
            rows.append(dict(split=split_name,bin=b,n=int(m.sum()),
                mean_probability=float(np.mean(score[m])),observed_rate=float(np.mean(y[m]))))
    return rows

def run(out: Path, mlflow_uri=None):
    out.mkdir(parents=True,exist_ok=True)
    df, quality = clean(generate())
    parts=split(df)
    models=fit_models(parts["train"])
    all_scores={k:scores(models,v) for k,v in parts.items()}
    val=parts["validation"]
    val_ap={k:float(average_precision_score(val[TARGET],all_scores["validation"][k])) for k in MODELS}
    # Choose probability model using only validation AP; anomaly baselines remain comparisons.
    selected=max(CLASSIFIERS,key=val_ap.get)
    threshold=float(np.quantile(all_scores["validation"][selected],.90))
    comparisons=[]; policies=[]; groups=[]; drifts=[]; reliability=[]
    for name, block in parts.items():
        y=block[TARGET].to_numpy()
        for model, s in all_scores[name].items():
            stats=confusion(y, top_budget(s,block.claim_id))
            comparisons.append(dict(split=name,model=model,n=len(y),prevalence=float(y.mean()),
                average_precision=float(average_precision_score(y,s)),
                brier=float(brier_score_loss(y,s)) if model in CLASSIFIERS else None, **stats))
        if name!="train":
            s=all_scores[name][selected]; flagged=s>=threshold
            policies.append(dict(split=name,n=len(y),prevalence=float(y.mean()),**confusion(y,flagged)))
            for channel in sorted(block.channel.unique()):
                m=(block.channel==channel).to_numpy()
                groups.append(dict(split=name,channel=channel,n=int(m.sum()),prevalence=float(y[m].mean()),
                                   **confusion(y[m],flagged[m])))
            for f in FEATURES:
                drifts.append(dict(split=name,feature=f,psi=psi(parts["train"][f],block[f])))
            drifts.append(dict(split=name,feature="model_score",
                psi=psi(all_scores["train"][selected],s)))
            reliability.extend(calibration(y,s,name))
    comp, policy, subgroup, drift, cal = map(pd.DataFrame,[comparisons,policies,groups,drifts,reliability])
    for name,table in [("comparison",comp),("review_policy",policy),("channel_audit",subgroup),
                       ("drift",drift),("calibration",cal)]:
        table.to_csv(out/f"{name}.csv",index=False,float_format="%.8f")
    # Permutation importance on validation, not independent holdout; association, not causality.
    importance=permutation_importance(models[selected],val[FEATURES],val[TARGET],
        scoring="average_precision",n_repeats=8,random_state=SEED,n_jobs=1)
    pd.DataFrame(dict(feature=FEATURES,mean_ap_drop=importance.importances_mean,
        std_ap_drop=importance.importances_std)).sort_values("mean_ap_drop",ascending=False).to_csv(
        out/"feature_importance.csv",index=False,float_format="%.8f")
    hold=parts["holdout"]
    ci=cluster_bootstrap(hold,all_scores["holdout"][selected],all_scores["holdout"]["rules"])
    summary=dict(data="generated fictional claims (2025 simulation)",seed=SEED,quality=quality,
        splits={k:{"n":len(v),"positive":int(v[TARGET].sum()),"months":[int(v.month.min()),int(v.month.max())]}
            for k,v in parts.items()}, validation_ap=val_ap, selected=selected,
        frozen_threshold=threshold, holdout_ap_delta_vs_rules_cluster_bootstrap_95pct=ci,
        bootstrap_replicates=200, review_budget=.10,
        versions={"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
                  "scikit_learn":sklearn.__version__})
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    from .dashboard import draw
    draw(out,parts,all_scores,comp,policy,drift,cal,selected)
    if mlflow_uri:
        from .tracking import log_experiment
        log_experiment(mlflow_uri, summary, comp, out)
    print(json.dumps(summary,indent=2))
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"reports")
    p.add_argument("--mlflow-uri",help="Optional local MLflow tracking URI; install requirements-mlflow.txt")
    args=p.parse_args()
    run(args.out,args.mlflow_uri)

if __name__=="__main__":
    main()
