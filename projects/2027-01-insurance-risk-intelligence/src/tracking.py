"""Optional local MLflow logger; no network or credential requirements."""
from pathlib import Path
from urllib.parse import urlparse

def log_experiment(uri, summary, comparison, out):
    parsed=urlparse(uri)
    if parsed.scheme not in ("","file","sqlite"):
        raise ValueError("Only local file or SQLite tracking URIs in this demo")
    import mlflow
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("synthetic-claims-review")
    with mlflow.start_run(run_name="temporal-risk-study"):
        mlflow.log_params({"seed":summary["seed"],"selected":summary["selected"],
                           "review_budget":summary["review_budget"],"synthetic":True})
        mlflow.log_metric("threshold",summary["frozen_threshold"])
        for row in comparison.itertuples():
            mlflow.log_metric(f"{row.split}_{row.model}_ap",row.average_precision)
        for path in sorted(Path(out).glob("*")):
            if path.is_file():
                mlflow.log_artifact(str(path))
