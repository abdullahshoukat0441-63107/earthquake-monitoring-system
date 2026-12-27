import json
import os
import pickle
import sqlite3
import zipfile
from collections import OrderedDict
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from config import MLFLOW_TRACKING_URI, ML_RESULTS_FILE, TORCH_MODEL_FILE, TORCH_RESULTS_FILE
from ml import build_preprocessing, load_clean_data

WEB_DATA_FOLDER = "web/data"
WEB_CHARTS_FOLDER = "web/charts"
MODEL_EXPORT_FILE = f"{WEB_DATA_FOLDER}/model_export.json"
MLFLOW_EXPORT_FILE = f"{WEB_DATA_FOLDER}/mlflow_runs.json"

LINEAR_LAYERS = [("hidden_1", "net.0."), ("hidden_2", "net.3."), ("output", "net.6.")]

RANDOM_STATE = 42   
TEST_SIZE = 0.2

STORAGE_DTYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "BFloat16Storage": np.float32,   # nearest numpy dtype
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}

def _rebuild_tensor(storage, storage_offset, size, stride, *args, **kwargs):
    itemsize = storage.dtype.itemsize
    if len(size) == 0:
        return storage[storage_offset]
    flat = storage[storage_offset:]
    strides = tuple(s * itemsize for s in stride)
    return np.lib.stride_tricks.as_strided(flat, shape=tuple(size), strides=strides).copy()

class _TorchUnpickler(pickle.Unpickler):
    def __init__(self, file, zf, prefix):
        super().__init__(file)
        self.zf = zf
        self.prefix = prefix  

    def find_class(self, module, name):
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _rebuild_tensor
        if module == "torch" and name in STORAGE_DTYPES:
            return name   
        return super().find_class(module, name)

    def persistent_load(self, saved_id):
        _, storage_type, key, _location, _numel = saved_id
        path = f"{self.prefix}/data/{key}"
        return np.frombuffer(self.zf.read(path), dtype=STORAGE_DTYPES[storage_type])

def load_state_dict(pt_path):
    with zipfile.ZipFile(pt_path) as zf:
        pkl_name = next(n for n in zf.namelist() if n.endswith("data.pkl"))
        prefix = pkl_name[: -len("data.pkl")].rstrip("/")
        with zf.open(pkl_name) as f:
            return _TorchUnpickler(f, zf, prefix).load()

def export_model():
    state = load_state_dict(TORCH_MODEL_FILE)
    layers = []
    for name, prefix in LINEAR_LAYERS:
        W = np.asarray(state[prefix + "weight"], dtype=np.float32)
        b = np.asarray(state[prefix + "bias"], dtype=np.float32)
        layers.append({
            "name": name,
            "units": int(W.shape[0]),
            "W": np.round(W, 8).tolist(),
            "b": np.round(b, 8).tolist(),
        })

    df = load_clean_data()
    X = df[["depth_km", "latitude", "longitude", "region"]]
    y = df["magnitude"]
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    prep = build_preprocessing()
    prep.fit(X_trainval)

    num = prep.named_transformers_["num"]
    cat = prep.named_transformers_["cat"]
    enc = cat.named_steps["onehot"]
    infreq_arr = enc.infrequent_categories_[0] if enc.infrequent_categories_ is not None else []
    infrequent = [str(c) for c in (list(infreq_arr) if infreq_arr is not None else [])]
    frequent = [str(c) for c in enc.categories_[0] if str(c) not in infrequent]
    region_categories = frequent + (["infrequent_sklearn"] if infrequent else [])
    preprocessing = {
        "numeric_features": ["depth_km", "latitude", "longitude"],
        "numeric_median": [round(float(v), 6) for v in num.named_steps["imputer"].statistics_],
        "numeric_mean": [round(float(v), 8) for v in num.named_steps["scaler"].mean_],
        "numeric_scale": [round(float(v), 8) for v in num.named_steps["scaler"].scale_],
        "region_feature": "region",
        "region_categories": region_categories,
        "region_infrequent": infrequent,
    }

    def dense(part):
        m = prep.transform(part)
        return (m.toarray() if hasattr(m, "toarray") else m).astype(np.float32)
    def manual_vector(row):
        values = []
        for i, feature in enumerate(preprocessing["numeric_features"]):
            v = row[feature]
            if pd.isna(v):
                v = preprocessing["numeric_median"][i]
            values.append((float(v) - preprocessing["numeric_mean"][i]) / preprocessing["numeric_scale"][i])
        region = str(row["region"])
        onehot = [0.0] * len(region_categories)
        if region in frequent:
            onehot[frequent.index(region)] = 1.0
        elif region in infrequent:
            onehot[len(frequent)] = 1.0   # the shared infrequent bucket
        return np.array(values + onehot, dtype=np.float32)

    check_rows = pd.concat([X_test.iloc[:20], X_test.iloc[[60]].assign(region=infrequent[0]),
                            X_test.iloc[[60]].assign(region="Atlantis (unseen)")])
    sklearn_matrix = dense(check_rows)
    manual_matrix = np.vstack([manual_vector(r) for _, r in check_rows.iterrows()])
    if not np.allclose(sklearn_matrix, manual_matrix, atol=1e-5):
        raise SystemExit("Manual feature building does not match sklearn's transform - aborting.")
    print(f"Feature-building check: {len(check_rows)} rows match sklearn exactly "
          f"(width {sklearn_matrix.shape[1]}, incl. rare + unseen region).")

    def forward(Xm):
        a = Xm
        for i, layer in enumerate(layers):
            a = a @ np.asarray(layer["W"], dtype=np.float32).T + np.asarray(layer["b"], dtype=np.float32)
            if i < len(layers) - 1:
                a = np.maximum(a, 0)   # ReLU (dropout is off at inference)
        return a[:, 0]

    mae = float(np.abs(forward(dense(X_test)) - y_test.to_numpy()).mean())
    with open(TORCH_RESULTS_FILE) as f:
        expected = float(json.load(f)["test_mae"])
    print(f"Recomputed test MAE {mae:.6f} vs recorded {expected:.6f}")
    if abs(mae - expected) > 2e-3:
        raise SystemExit("Exported model does not reproduce the recorded test MAE - aborting.")

    samples = []
    for idx in (7, 500, 1500):
        row = X_test.iloc[idx]
        vec = dense(X_test.iloc[[idx]])[0]
        samples.append({
            "input": {"depth_km": float(row["depth_km"]), "latitude": float(row["latitude"]),
                      "longitude": float(row["longitude"]), "region": str(row["region"])},
            "vector": [round(float(v), 6) for v in vec],
            "predicted": round(float(forward(dense(X_test.iloc[[idx]]))[0]), 4),
            "actual": float(y_test.iloc[idx]),
        })

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_model": TORCH_MODEL_FILE,
        "verified": {"test_mae_recomputed": round(mae, 6), "test_mae_recorded": expected,
                     "test_rows": int(len(X_test))},
        "preprocessing": preprocessing,
        "layers": layers,
        "samples": samples,
    }
    os.makedirs(WEB_DATA_FOLDER, exist_ok=True)
    with open(MODEL_EXPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(f"Saved {MODEL_EXPORT_FILE} "
          f"({os.path.getsize(MODEL_EXPORT_FILE) // 1024} KB, "
          f"{len(preprocessing['region_categories'])} region categories)")
    return report

def export_mlflow():
    db_path = MLFLOW_TRACKING_URI.replace("sqlite:///", "")
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row

    def rows(q, *args):
        return [dict(r) for r in con.execute(q, args)]

    def params_of(run_id):
        return {r["key"]: r["value"] for r in rows(
            "SELECT key, value FROM params WHERE run_uuid=?", run_id)}

    def metrics_of(run_id):
        return {r["key"]: r["value"] for r in rows(
            "SELECT key, value FROM latest_metrics WHERE run_uuid=?", run_id)}

    def curve_of(run_id, key):
        points = rows(
            "SELECT step, value FROM metrics WHERE run_uuid=? AND key=? ORDER BY step",
            run_id, key)
        return {"step": [p["step"] for p in points], "value": [round(p["value"], 6) for p in points]}

    def tags_of(run_id):
        return {r["key"]: r["value"] for r in rows(
            "SELECT key, value FROM tags WHERE run_uuid=?", run_id)}

    experiments = rows("SELECT experiment_id, name FROM experiments WHERE name='earthquake-magnitude'")
    if not experiments:
        raise SystemExit("Experiment 'earthquake-magnitude' not found in the MLflow store.")
    exp_id = experiments[0]["experiment_id"]

    runs = rows(
        "SELECT run_uuid, name, status, start_time, end_time FROM runs "
        "WHERE experiment_id=? AND lifecycle_stage='active'", exp_id)

    parent = next(r for r in runs if r["name"] == "pytorch-mlp")
    trial_rows = rows(
        "SELECT t.run_uuid, t.name, t.status, t.start_time, t.end_time FROM runs t "
        "JOIN tags g ON g.run_uuid=t.run_uuid AND g.key='mlflow.parentRunId' "
        "WHERE g.value=?", parent["run_uuid"])

    trials = []
    for t in trial_rows:
        m = metrics_of(t["run_uuid"])
        curves = {k: curve_of(t["run_uuid"], k) for k in ("train_loss", "val_mae")}
        trials.append({
            "number": int(t["name"].split("_")[-1]),
            "run_id": t["run_uuid"],
            "name": t["name"],
            "status": t["status"],
            "started_at": t["start_time"],
            "ended_at": t["end_time"],
            "duration_s": round((t["end_time"] - t["start_time"]) / 1000, 1),
            "params": params_of(t["run_uuid"]),
            "best_val_mae": float(m["best_val_mae"]),
            "best_epoch": int(m["best_epoch"]),
            "n_epochs": max(curves["val_mae"]["step"]) if curves["val_mae"]["step"] else 0,
            "curves": curves,
        })
    trials.sort(key=lambda t: t["number"])

    parent_curves = {k: curve_of(parent["run_uuid"], k) for k in ("train_loss", "val_mae")}
    parent_tags = tags_of(parent["run_uuid"])
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tracking_uri": MLFLOW_TRACKING_URI,
        "experiment": {"name": "earthquake-magnitude", "study": "earthquake-magnitude-tuning"},
        "parent_run": {
            "run_id": parent["run_uuid"],
            "name": parent["name"],
            "status": parent["status"],
            "started_at": parent["start_time"],
            "ended_at": parent["end_time"],
            "duration_s": round((parent["end_time"] - parent["start_time"]) / 1000, 1),
            "params": params_of(parent["run_uuid"]),
            "metrics": metrics_of(parent["run_uuid"]),
            "tags": {k: v for k, v in parent_tags.items() if k.startswith("mlflow.")},
            "curves": parent_curves,
        },
        "trials": trials,
    }

    import glob
    mlmodel_paths = glob.glob("mlruns/1/models/*/artifacts/MLmodel")
    if mlmodel_paths:
        try:
            import yaml
            with open(mlmodel_paths[0]) as f:
                mlmodel = yaml.safe_load(f)
        except ImportError:
            mlmodel = None
        if mlmodel:
            meta = mlmodel.get("metadata", {})   # newer MLflow nests it; older keeps top-level keys
            py_flavor = mlmodel.get("flavors", {}).get("pytorch", {}) or {}
            report["logged_model"] = {
                "model_id": meta.get("model_uuid") or mlmodel.get("model_uuid"),
                "run_id": meta.get("run_id") or mlmodel.get("run_id"),
                "flavors": {
                    "pytorch": py_flavor,
                    "python_function": {
                        k: v for k, v in (mlmodel.get("flavors", {}).get("python_function", {}) or {}).items()
                        if k in ("python_version", "loader_module")
                    },
                },
                "signature": mlmodel.get("signature"),
                "size_bytes": meta.get("model_size_bytes") or mlmodel.get("model_size_bytes"),
            }

    os.makedirs(WEB_DATA_FOLDER, exist_ok=True)
    with open(MLFLOW_EXPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(f"Saved {MLFLOW_EXPORT_FILE} (parent run + {len(trials)} trials)")

    os.makedirs(WEB_CHARTS_FOLDER, exist_ok=True)
    for src, dst in [
        (ML_RESULTS_FILE, f"{WEB_DATA_FOLDER}/ml_results.json"),
        (TORCH_RESULTS_FILE, f"{WEB_DATA_FOLDER}/torch_results.json"),
        ("charts/6_predicted_vs_actual.png", f"{WEB_CHARTS_FOLDER}/6_predicted_vs_actual.png"),
        ("charts/7_torch_predicted_vs_actual.png", f"{WEB_CHARTS_FOLDER}/7_torch_predicted_vs_actual.png"),
    ]:
        if os.path.exists(src):
            with open(src, "rb") as a, open(dst, "wb") as b:
                b.write(a.read())
            print("Copied", src, "->", dst)
    return report


if __name__ == "__main__":
    export_model()
    print()
    export_mlflow()
    print("\nDone. The web app can now run the model and show the MLflow history.")
