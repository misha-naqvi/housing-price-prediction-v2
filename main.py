"""Housing Price Prediction v2.

Second iteration of my housing price ML project, rebuilt with a leak-free
pipeline:
- scaler is fitted on the training split only (sklearn Pipeline)
- all hyperparameters are selected on the validation split, never the test set
- proper classifiers for the median-price classification task
- data is loaded from the local data/ folder (no external downloads)

Models: KNN, Decision Tree, Neural Network (MLP), and Kernel Ridge
Regression implemented from scratch (linear / polynomial / RBF kernels).
Datasets: Boston Housing (506 records) and Ames Housing (2,930 records).
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from krr import KernelRidgeRegressorScratch

RANDOM_STATE = 42
RESULTS_DIR = "results"


def load_boston():
    df = pd.read_csv("data/BostonHousing.csv")
    return df.drop(columns=["medv"]), df["medv"]


def load_ames():
    df = pd.read_csv("data/AmesHousing.csv")
    X = df.select_dtypes(include=["float64", "int64"]).drop(columns=["SalePrice"])
    X = X.dropna(axis=1)
    return X, df["SalePrice"]


def split(X, y):
    """70% train / 15% validation / 15% test."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def scaled(model):
    """Pipeline so the scaler only ever sees training data."""
    return Pipeline([("scaler", MinMaxScaler()), ("model", model)])


def tune_regressor(candidates, X_train, y_train, X_val, y_val):
    """Pick the candidate with the best validation R2."""
    best_name, best_model, best_score = None, None, -np.inf
    for name, model in candidates:
        model.fit(X_train, y_train)
        score = r2_score(y_val, model.predict(X_val))
        if score > best_score:
            best_name, best_model, best_score = name, model, score
    return best_name, best_model, best_score


def tune_classifier(candidates, X_train, y_train, X_val, y_val):
    best_name, best_model, best_score = None, None, -np.inf
    for name, model in candidates:
        model.fit(X_train, y_train)
        score = accuracy_score(y_val, model.predict(X_val))
        if score > best_score:
            best_name, best_model, best_score = name, model, score
    return best_name, best_model, best_score


def regression_candidates():
    cands = []
    for k in range(3, 16, 2):
        cands.append((f"KNN k={k}", scaled(KNeighborsRegressor(n_neighbors=k))))
    for d in range(2, 21):
        cands.append(
            (f"Decision Tree depth={d}",
             scaled(DecisionTreeRegressor(max_depth=d, random_state=RANDOM_STATE)))
        )
    for arch in [(64,), (64, 64), (128, 64), (128, 64, 32), (256, 128)]:
        cands.append(
            (f"MLP {arch}",
             scaled(MLPRegressor(hidden_layer_sizes=arch, activation="relu",
                                 max_iter=2000, random_state=RANDOM_STATE)))
        )
    for degree in range(1, 7):
        for alpha in (0.1, 1.0, 10.0):
            cands.append(
                (f"KRR poly d={degree} alpha={alpha}",
                 scaled(KernelRidgeRegressorScratch(kernel="poly", degree=degree,
                                                    alpha=alpha)))
            )
    for sigma in (0.5, 1.0, 2.0, 3.0):
        cands.append(
            (f"KRR rbf sigma={sigma}",
             scaled(KernelRidgeRegressorScratch(kernel="rbf", sigma=sigma, alpha=1.0)))
        )
    cands.append(("KRR linear",
                  scaled(KernelRidgeRegressorScratch(kernel="linear", alpha=1.0))))
    return cands


def classification_candidates():
    cands = []
    for k in range(3, 16, 2):
        cands.append((f"KNN k={k}", scaled(KNeighborsClassifier(n_neighbors=k))))
    for d in range(2, 21):
        cands.append(
            (f"Decision Tree depth={d}",
             scaled(DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE)))
        )
    for arch in [(64,), (64, 64), (128, 64), (128, 64, 32)]:
        cands.append(
            (f"MLP {arch}",
             scaled(MLPClassifier(hidden_layer_sizes=arch, activation="relu",
                                  max_iter=2000, random_state=RANDOM_STATE)))
        )
    return cands


def family_of(name):
    return name.split(" ")[0] if not name.startswith("Decision") else "Decision Tree"


def run_dataset(label, X, y):
    X_train, X_val, X_test, y_train, y_val, y_test = split(X, y)
    results = {"dataset": label, "records": int(len(X)), "features": int(X.shape[1])}

    # --- Regression: tune each family on validation, score once on test ---
    reg_rows = []
    families = {}
    for name, model in regression_candidates():
        families.setdefault(family_of(name), []).append((name, model))
    for family, cands in families.items():
        best_name, best_model, val_r2 = tune_regressor(
            cands, X_train, y_train, X_val, y_val
        )
        preds = best_model.predict(X_test)
        reg_rows.append({
            "model_family": family,
            "best_config": best_name,
            "validation_r2": round(float(val_r2), 4),
            "test_r2": round(float(r2_score(y_test, preds)), 4),
            "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 2),
        })
        print(f"[{label}] {best_name}: val R2={val_r2:.4f} "
              f"test R2={reg_rows[-1]['test_r2']:.4f}")
    results["regression"] = reg_rows

    # --- Classification: above / below median price ---
    median = np.median(y_train)
    y_train_bin = (y_train > median).astype(int)
    y_val_bin = (y_val > median).astype(int)
    y_test_bin = (y_test > median).astype(int)
    cls_rows = []
    families = {}
    for name, model in classification_candidates():
        families.setdefault(family_of(name), []).append((name, model))
    for family, cands in families.items():
        best_name, best_model, val_acc = tune_classifier(
            cands, X_train, y_train_bin, X_val, y_val_bin
        )
        test_acc = accuracy_score(y_test_bin, best_model.predict(X_test))
        cls_rows.append({
            "model_family": family,
            "best_config": best_name,
            "validation_accuracy": round(float(val_acc), 4),
            "test_accuracy": round(float(test_acc), 4),
        })
        print(f"[{label}] {best_name} (cls): val acc={val_acc:.4f} "
              f"test acc={test_acc:.4f}")
    results["classification"] = cls_rows
    return results


def plot_comparison(all_results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, res in zip(axes, all_results):
        rows = res["regression"]
        ax.bar([r["model_family"] for r in rows],
               [r["test_r2"] for r in rows], color="#4C72B0")
        ax.set_title(f"{res['dataset']} — test R² by model")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=20)
        for i, r in enumerate(rows):
            ax.text(i, r["test_r2"] + 0.02, f"{r['test_r2']:.2f}",
                    ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"), dpi=150)
    plt.close()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_results = []
    for label, loader in [("Boston Housing", load_boston),
                          ("Ames Housing", load_ames)]:
        X, y = loader()
        all_results.append(run_dataset(label, X, y))

    with open(os.path.join(RESULTS_DIR, "results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    rows = []
    for res in all_results:
        for r in res["regression"]:
            rows.append({"dataset": res["dataset"], "task": "regression", **r})
        for r in res["classification"]:
            rows.append({"dataset": res["dataset"], "task": "classification", **r})
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "results.csv"), index=False)

    plot_comparison(all_results)
    print("\nSaved results/results.json, results/results.csv, "
          "results/model_comparison.png")


if __name__ == "__main__":
    main()
