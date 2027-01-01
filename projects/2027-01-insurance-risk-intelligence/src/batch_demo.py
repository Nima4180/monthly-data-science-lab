"""Offline scoring demo on generated fictional records; no external claim data accepted."""
import argparse
import json
from sklearn.metrics import average_precision_score
from .study import clean, split, fit_models, scores, top_budget, CLASSIFIERS
from .simulator import generate, TARGET

def demo(share):
    parts=split(clean(generate())[0]); models=fit_models(parts["train"])
    val_scores=scores(models,parts["validation"])
    chosen=max(CLASSIFIERS,key=lambda k: average_precision_score(parts["validation"][TARGET],val_scores[k]))
    batch=parts["stress"]
    risk=scores(models,batch)[chosen]
    flagged=top_budget(risk,batch.claim_id,share)
    return {"fictional_data_only":True,"model":chosen,"records":len(batch),
            "simulated_review_queue_size":int(flagged.sum()),"review_share":share,
            "warning":"Educational workload simulation, no real insurance actions."}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--share",type=float,default=.10)
    a=p.parse_args()
    if not 0<a.share<1: p.error("--share must be between zero and one")
    print(json.dumps(demo(a.share),indent=2))
