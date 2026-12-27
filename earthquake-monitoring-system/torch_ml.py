import json
import os
import mlflow
import mlflow.pytorch
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from config import (
    CHARTS_FOLDER,
    CLEAN_CSV_FILE,
    ML_RESULTS_FILE,
    MLFLOW_TRACKING_URI,
    TORCH_MODEL_FILE,
    TORCH_RESULTS_FILE,
)
from ml import build_preprocessing, load_clean_data

sns.set_theme(style="whitegrid", context="notebook")
BLUE = "#3f86a8"

RANDOM_STATE = 42        
TEST_SIZE = 0.2          
VAL_SIZE = 0.15          
BATCH_SIZE = 256
N_TRIALS = 10            
MAX_EPOCHS = 30          
PATIENCE = 4             
EXPERIMENT_NAME = "earthquake-magnitude"


class MagnitudeNet(nn.Module):
    def __init__(self, n_features, hidden_units, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, hidden_units // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_units // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def make_tensors(prep, X_fit, X_other, y_fit, y_other):
    prep.fit(X_fit)
    def to_matrix(X):
        m = prep.transform(X)
        m = m.toarray() if hasattr(m, "toarray") else m
        return m.astype("float32")
    return (
        torch.from_numpy(to_matrix(X_fit)), torch.from_numpy(y_fit.to_numpy().astype("float32")),
        torch.from_numpy(to_matrix(X_other)), torch.from_numpy(y_other.to_numpy().astype("float32")),
    )


def evaluate(model, X_t, y_t):
    model.eval()
    with torch.no_grad():
        preds = model(X_t).cpu().numpy()
    truth = y_t.cpu().numpy()
    mae = float(np.abs(preds - truth).mean())
    rmse = float(np.sqrt(((preds - truth) ** 2).mean()))
    ss_res = ((truth - preds) ** 2).sum()
    ss_tot = ((truth - truth.mean()) ** 2).sum()
    return mae, rmse, float(1 - ss_res / ss_tot), preds


def train_model(model, train_loader, X_val, y_val, lr, weight_decay):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()   
    best_val, best_epoch, best_state, patience_left = float("inf"), 0, None, PATIENCE

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
        train_loss = epoch_loss / len(train_loader.dataset)

        val_mae, _, _, _ = evaluate(model, X_val, y_val)
        mlflow.log_metric("train_loss", train_loss, step=epoch)
        mlflow.log_metric("val_mae", val_mae, step=epoch)

        if val_mae < best_val:
            best_val, best_epoch, patience_left = val_mae, epoch, PATIENCE
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_left -= 1
            if patience_left == 0:
                break

    model.load_state_dict(best_state) 
    return best_val, best_epoch


def objective(trial, train_loader, X_val, y_val, n_features, device):
    params = {
        "hidden_units": trial.suggest_categorical("hidden_units", [32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
    }
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        mlflow.log_params(params)
        torch.manual_seed(RANDOM_STATE)
        model = MagnitudeNet(n_features, params["hidden_units"], params["dropout"]).to(device)
        best_val, best_epoch = train_model(
            model, train_loader, X_val, y_val, params["lr"], params["weight_decay"]
        )
        mlflow.log_metrics({"best_val_mae": best_val, "best_epoch": best_epoch})
        trial.set_user_attr("best_epoch", best_epoch)
    return best_val


def save_chart(y_test, preds, path):
    os.makedirs(CHARTS_FOLDER, exist_ok=True)
    plt.figure(figsize=(7, 7))
    plt.scatter(y_test, preds, alpha=0.25, s=8, color=BLUE)
    limit = max(float(y_test.max()), float(preds.max())) + 0.5
    plt.plot([0, limit], [0, limit], color="#c4243b", linewidth=1)   # perfect-guess line
    plt.xlim(0, limit)
    plt.ylim(0, limit)
    plt.title("PyTorch net: predicted vs actual magnitude (held-out test set)")
    plt.xlabel("Actual magnitude")
    plt.ylabel("Predicted magnitude")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print("Saved chart to", path)


def run_torch_ml():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    df = load_clean_data()
    X = df[["depth_km", "latitude", "longitude", "region"]]
    y = df["magnitude"]

    from sklearn.model_selection import train_test_split
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=VAL_SIZE, random_state=RANDOM_STATE
    )
    print(f"Training rows: {len(X_train)} | tuning rows: {len(X_val)} | held-out test rows: {len(X_test)}")

  
    Xtr, ytr, Xva, yva = make_tensors(build_preprocessing(), X_train, X_val, y_train, y_val)
    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH_SIZE, shuffle=True)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="pytorch-mlp") as parent_run:
        mlflow.log_params({
            "model": "MagnitudeNet (2 hidden layers)",
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "n_trials": N_TRIALS,
            "features": ", ".join(X.columns),
        })

        sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
        study = optuna.create_study(direction="minimize", sampler=sampler,
                                    study_name="earthquake-magnitude-tuning")
        study.optimize(
            lambda t: objective(t, train_loader, Xva, yva, Xtr.shape[1], device),
            n_trials=N_TRIALS,
        )
        best = study.best_trial
        best_params = best.params
        print(f"\nBest hyperparameters (trial {best.number}):", best_params)
        print(f"Best validation MAE across trials: {best.value:.3f}")

        Xfit, yfit, Xte, yte = make_tensors(
            build_preprocessing(), X_trainval, X_test, y_trainval, y_test
        )
        fit_loader = DataLoader(TensorDataset(Xfit, yfit), batch_size=BATCH_SIZE, shuffle=True)
        torch.manual_seed(RANDOM_STATE)
        final_model = MagnitudeNet(
            Xfit.shape[1], best_params["hidden_units"], best_params["dropout"]
        ).to(device)
        _, final_epochs = train_model(
            final_model, fit_loader, Xva, yva,
            best_params["lr"], best_params["weight_decay"],
        )
        test_mae, test_rmse, test_r2, preds = evaluate(final_model, Xte, yte)

        print("\n--- Held-out test set (data the network never saw) ---")
        print(f"MAE:  {test_mae:.3f}   (average miss, in magnitude units)")
        print(f"RMSE: {test_rmse:.3f}")
        print(f"R^2:  {test_r2:.3f}")

        baseline = None
        if os.path.exists(ML_RESULTS_FILE):
            with open(ML_RESULTS_FILE) as f:
                baseline = json.load(f).get("test_mae")
            print(f"For comparison, Project 2's sklearn forest scored MAE {baseline:.3f}.")

        os.makedirs(os.path.dirname(TORCH_MODEL_FILE), exist_ok=True)
        torch.save(final_model.state_dict(), TORCH_MODEL_FILE)
        print("\nSaved weights to", TORCH_MODEL_FILE)

        report = {
            "features": list(X.columns),
            "n_train": len(X_train), "n_val": len(X_val), "n_test": len(X_test),
            "n_trials": N_TRIALS,
            "best_params": best_params,
            "best_val_mae": best.value,
            "final_epochs": final_epochs,
            "test_mae": test_mae, "test_rmse": test_rmse, "test_r2": test_r2,
            "sklearn_baseline_mae": baseline,
            "mlflow_experiment": EXPERIMENT_NAME,
        }
        with open(TORCH_RESULTS_FILE, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print("Saved metrics to", TORCH_RESULTS_FILE)

        chart_path = f"{CHARTS_FOLDER}/7_torch_predicted_vs_actual.png"
        save_chart(pd.Series(y_test.to_numpy(), index=y_test.index), pd.Series(preds), chart_path)

        mlflow.log_metrics({"test_mae": test_mae, "test_rmse": test_rmse, "test_r2": test_r2})
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_artifact(chart_path)
        mlflow.log_artifact(TORCH_RESULTS_FILE)

        mlflow.pytorch.log_model(
            final_model,
            name="final_model",
            input_example=Xte[:5].cpu().numpy(),
        )
        print("Logged final model to MLflow run", parent_run.info.run_id)

    print("\nMLflow tracking store:", MLFLOW_TRACKING_URI)
    print("See every run in your browser:  mlflow ui --port 5000  ->  http://localhost:5000")


if __name__ == "__main__":
    run_torch_ml()
