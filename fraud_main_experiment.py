# %% [markdown]
# # Main experiment: Logistic Regression vs Random Forest (full ULB dataset)
# Same pipeline as the pilot study (Appendix D of the proposal), but:
#   * full dataset (284,807 transactions)
#   * five random seeds (42-46)
#   * every model trained on BOTH the undersampled and the original training set
#     -> 2 models x 2 training sets x 5 seeds = 20 runs
# Put creditcard.csv in the same folder as this file, then run all cells.
# Expected run time: roughly 5-15 minutes (Random Forest on the full training set is the slow part).

# %%
# %pip install pandas scikit-learn   # uncomment if needed

# %%
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CSV_PATH = "creditcard.csv"
SEEDS = [42, 43, 44, 45, 46]

# %% [markdown]
# ## 1. Load and verify the dataset (Results section 4.2)

# %%
df = pd.read_csv(CSV_PATH)
class_counts = df["Class"].value_counts()
data_info = {
    "rows": int(df.shape[0]),
    "cols": int(df.shape[1]),
    "legit": int(class_counts.get(0, 0)),
    "fraud": int(class_counts.get(1, 0)),
    "missing": int(df.isnull().sum().sum()),
    "duplicates": int(df.duplicated().sum()),   # only for your own information (limitation)
}
print("DATASET CHECK:", data_info)
print("Fraud share (%):", round(100 * data_info["fraud"] / data_info["rows"], 4))

# %% [markdown]
# ## 2. The pipeline (identical to the pilot, split FIRST)

# %%
def run_one_seed(data, seed):
    X = data.drop(columns="Class")
    y = data["Class"]

    # Step 1: stratified 80/20 split BEFORE any scaling or resampling
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)

    # Step 2: scale Time and Amount (scaler fitted on the training set only)
    cols = ["Time", "Amount"]
    scaler = StandardScaler()
    X_train, X_test = X_train.copy(), X_test.copy()
    X_train[cols] = scaler.fit_transform(X_train[cols])
    X_test[cols] = scaler.transform(X_test[cols])

    # Step 3: random undersampling of the TRAINING set only
    train = X_train.assign(Class=y_train)
    fraud = train[train["Class"] == 1]
    legit = train[train["Class"] == 0].sample(n=len(fraud), random_state=seed)
    bal = pd.concat([fraud, legit]).sample(frac=1, random_state=seed)
    X_bal, y_bal = bal.drop(columns="Class"), bal["Class"]

    split_info = {
        "seed": seed,
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "train_fraud": int(y_train.sum()), "train_legit": int((y_train == 0).sum()),
        "test_fraud": int(y_test.sum()), "test_legit": int((y_test == 0).sum()),
        "bal_fraud": int(y_bal.sum()), "bal_legit": int((y_bal == 0).sum()),
    }

    # Step 4: train both models on both training sets, evaluate on the untouched test set
    makers = {
        "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=100, random_state=seed, n_jobs=-1),
    }
    sets = {"undersampled": (X_bal, y_bal), "original": (X_train, y_train)}

    runs = []
    for model_name, make in makers.items():
        for train_name, (Xt, yt) in sets.items():
            t0 = time.time()
            model = make().fit(Xt, yt)
            pred = model.predict(X_test)
            tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
            runs.append({
                "seed": seed, "model": model_name, "train": train_name,
                "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
                "precision": float(precision_score(y_test, pred, zero_division=0)),
                "recall": float(recall_score(y_test, pred, zero_division=0)),
                "f1": float(f1_score(y_test, pred, zero_division=0)),
                "accuracy": float(accuracy_score(y_test, pred)),
                "seconds": round(time.time() - t0, 1),
            })
            print(f"  seed {seed} | {model_name:19s} | {train_name:12s} | "
                  f"TP={tp} FP={fp} FN={fn} TN={tn} | "
                  f"P={runs[-1]['precision']:.3f} R={runs[-1]['recall']:.3f} "
                  f"F1={runs[-1]['f1']:.3f} Acc={runs[-1]['accuracy']:.4f} "
                  f"({runs[-1]['seconds']}s)")
    return split_info, runs

# %% [markdown]
# ## 3. Run all five seeds

# %%
splits, all_runs = [], []
start = time.time()
for s in SEEDS:
    print(f"\n=== SEED {s} ===")
    sp, rs = run_one_seed(df, s)
    splits.append(sp)
    all_runs.extend(rs)
print("\nTotal time (minutes):", round((time.time() - start) / 60, 1))

res = pd.DataFrame(all_runs)
res.to_csv("results_per_seed.csv", index=False)

# %% [markdown]
# ## 4. Summary tables (mean +/- sample standard deviation over the five seeds)

# %%
metrics = ["precision", "recall", "f1", "accuracy"]
order = [("Logistic Regression", "original"), ("Logistic Regression", "undersampled"),
         ("Random Forest", "original"), ("Random Forest", "undersampled")]

def ms(series):                         # sample SD (ddof = 1)
    return series.mean(), series.std(ddof=1)

print("\n--- TABLE A: fraud-class performance, mean +/- SD (RQ1) ---")
for m, t in order:
    sub = res[(res.model == m) & (res.train == t)]
    cells = "  ".join(f"{k}={ms(sub[k])[0]:.3f}+/-{ms(sub[k])[1]:.3f}" for k in metrics)
    print(f"{m:19s} | {t:12s} | {cells}")

print("\n--- TABLE B: mean confusion-matrix counts (RQ1) ---")
for m, t in order:
    sub = res[(res.model == m) & (res.train == t)]
    print(f"{m:19s} | {t:12s} | TP={sub.TP.mean():.1f} FP={sub.FP.mean():.1f} "
          f"FN={sub.FN.mean():.1f} TN={sub.TN.mean():.1f}")

print("\n--- TABLE C: effect of undersampling = undersampled minus original, per seed (RQ2) ---")
for m in ["Logistic Regression", "Random Forest"]:
    u = res[(res.model == m) & (res.train == "undersampled")].sort_values("seed").reset_index(drop=True)
    o = res[(res.model == m) & (res.train == "original")].sort_values("seed").reset_index(drop=True)
    cells = []
    for k in ["precision", "recall", "f1"]:
        d = u[k] - o[k]
        cells.append(f"d_{k}={d.mean():+.3f}+/-{d.std(ddof=1):.3f}")
    f1_up = int((u["f1"] > o["f1"]).sum())
    print(f"{m:19s} | " + "  ".join(cells) +
          f" | FP {o.FP.mean():.1f}->{u.FP.mean():.1f} | FN {o.FN.mean():.1f}->{u.FN.mean():.1f}"
          f" | F1 rose in {f1_up}/5 seeds")

print("\n--- TABLE D: accuracy vs other metrics (RQ3) ---")
trivial_acc = np.mean([sp["test_legit"] / sp["n_test"] for sp in splits])
print(f"All-legitimate classifier: accuracy={trivial_acc:.4f} precision=0 recall=0 F1=0")
for m, t in order:
    sub = res[(res.model == m) & (res.train == t)]
    print(f"{m:19s} | {t:12s} | accuracy={sub.accuracy.mean():.4f}  F1={sub.f1.mean():.3f}")
acc_min, acc_max = res.groupby(["model", "train"]).accuracy.mean().agg(["min", "max"])
f1_min, f1_max = res.groupby(["model", "train"]).f1.mean().agg(["min", "max"])
print(f"Accuracy range across 4 configs: {acc_min:.4f} to {acc_max:.4f}")
print(f"F1 range across 4 configs:       {f1_min:.3f} to {f1_max:.3f}")

print("\n--- TABLE E: Logistic Regression vs Random Forest by mean F1 (RQ4) ---")
for t in ["original", "undersampled"]:
    lr = res[(res.model == "Logistic Regression") & (res.train == t)]["f1"]
    rf = res[(res.model == "Random Forest") & (res.train == t)]["f1"]
    diff = rf.mean() - lr.mean()
    big_sd = max(lr.std(ddof=1), rf.std(ddof=1))
    better = "Random Forest" if diff > 0 else "Logistic Regression"
    print(f"{t:12s} | LR F1={lr.mean():.3f} RF F1={rf.mean():.3f} | diff(RF-LR)={diff:+.3f} | "
          f"larger SD={big_sd:.3f} | exceeds larger SD: {abs(diff) > big_sd} | higher mean F1: {better}")

# %% [markdown]
# ## 5. Copy the block printed below and paste it back into the chat

# %%
payload = {"data": data_info, "splits": splits, "runs": all_runs}
with open("results_for_report.json", "w") as f:
    json.dump(payload, f, indent=1)
print("\n=========== COPY FROM THE NEXT LINE ===========")
print(json.dumps(payload))
print("=========== COPY UNTIL THE PREVIOUS LINE ===========")
