# %% [markdown]
# # Figures for the Results section (Logistic Regression vs Random Forest, credit card fraud)
# Reads the results you already produced (results_per_seed.csv) and draws one figure per research question.
# Nothing is re-trained: every bar, dot and number comes from your own 20 runs.
#
# Put this file in the same folder as results_per_seed.csv (and results_for_report.json, optional),
# then run all cells. The figures are saved as PNG files in a folder called "figures".

# %%
# %pip install pandas matplotlib numpy   # uncomment if needed

# %%
import json
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV_PATH = "results_per_seed.csv"
JSON_PATH = "results_for_report.json"      # optional: only used for the dataset counts in Figure 1
OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

LR, RF = "Logistic Regression", "Random Forest"
O, U = "original", "undersampled"
COL = {O: "#1f4e79", U: "#c55a11"}          # blue = original data, orange = undersampled data
COL_M = {LR: "#2e75b6", RF: "#548235"}      # blue = Logistic Regression, green = Random Forest
CONFIGS = [(LR, O), (LR, U), (RF, O), (RF, U)]
SHORT = {LR: "LR", RF: "RF"}
TLAB = {O: "original", U: "undersampled"}

res = pd.read_csv(CSV_PATH)
assert len(res) == 20, f"expected 20 runs, found {len(res)}"

def sub(m, t):
    return res[(res.model == m) & (res.train == t)].sort_values("seed")

def mean_sd(m, t, k):
    s = sub(m, t)[k]
    return s.mean(), s.std(ddof=1)

def cfg_label(m, t, newline=True):
    return f"{SHORT[m]}\n{TLAB[t]}" if newline else f"{SHORT[m]} / {TLAB[t]}"

def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path)
    print("saved", path)
    plt.show()

# test-set size and trivial-classifier accuracy (needs the split sizes; read from the JSON if present)
if os.path.exists(JSON_PATH):
    J = json.load(open(JSON_PATH))
    n_legit, n_fraud = J["data"]["legit"], J["data"]["fraud"]
    trivial_acc = float(np.mean([s["test_legit"] / s["n_test"] for s in J["splits"]]))
else:                                        # published dataset counts / values from the results
    n_legit, n_fraud = 284315, 492
    trivial_acc = 56864 / 56962

# %% [markdown]
# ## Figure 1 - The class imbalance (dataset, Section 4.2)

# %%
fig, ax = plt.subplots(figsize=(5.8, 3.6))
total = n_legit + n_fraud
bars = ax.bar(["Legitimate (Class 0)", "Fraudulent (Class 1)"], [n_legit, n_fraud],
              color=["#2e75b6", "#c00000"], width=0.55)
ax.set_yscale("log")
ax.set_ylabel("Number of transactions (log scale)")
ax.set_title("Figure 1. Class distribution of the dataset (N = {:,})".format(total))
for b, v in zip(bars, [n_legit, n_fraud]):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v:,}\n({100 * v / total:.3f}%)",
            ha="center", va="bottom", fontsize=10)
ax.set_ylim(1, 3e6)
fig.text(0.5, -0.04, f"Fraud is about 1 in {total / n_fraud:,.0f} transactions; the log scale is used so that both bars are visible.",
         ha="center", fontsize=8.5, style="italic")
save(fig, "figure1_class_distribution.png")

# %% [markdown]
# ## Figure 2 - Precision, recall and F1-score of the four configurations (RQ1)

# %%
metrics = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score")]
fig, ax = plt.subplots(figsize=(7.2, 4.0))
x = np.arange(len(CONFIGS))
w = 0.26
shades = ["#9dc3e6", "#2e75b6", "#1f4e79"]
for i, (k, lab) in enumerate(metrics):
    means = [mean_sd(m, t, k)[0] for m, t in CONFIGS]
    sds = [mean_sd(m, t, k)[1] for m, t in CONFIGS]
    bars = ax.bar(x + (i - 1) * w, means, w, yerr=sds, capsize=3, label=lab, color=shades[i],
                  error_kw={"elinewidth": 1})
    for b, v, sd in zip(bars, means, sds):
        ax.text(b.get_x() + b.get_width() / 2, v + sd + 0.015, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([cfg_label(m, t) for m, t in CONFIGS])
ax.set_ylim(0, 1.18)
ax.set_ylabel("Mean score on the fraud class")
ax.set_title("Figure 2. Fraud-class performance (mean ± SD over five seeds)")
ax.legend(ncol=3, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.02))
ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)
save(fig, "figure2_performance_by_configuration.png")

# %% [markdown]
# ## Figure 3 - Mean confusion matrices (RQ1)

# %%
fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.2))
for ax, (m, t) in zip(axes.ravel(), CONFIGS):
    s = sub(m, t)
    cm = np.array([[s.TN.mean(), s.FP.mean()], [s.FN.mean(), s.TP.mean()]])
    pct = cm / cm.sum(axis=1, keepdims=True)                      # row-normalised colours
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ptxt = f"{100 * pct[i, j]:.2f}%" if i == 0 else f"{100 * pct[i, j]:.1f}%"
            ax.text(j, i, f"{cm[i, j]:,.1f}\n({ptxt})", ha="center", va="center",
                    color="white" if pct[i, j] > 0.5 else "black", fontsize=9.5)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted\nlegitimate", "Predicted\nfraud"], fontsize=8.5)
    ax.set_yticklabels(["Actual\nlegitimate", "Actual\nfraud"], fontsize=8.5)
    ax.set_title(f"{m}\n({TLAB[t]} training data)", fontsize=10)
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.suptitle("Figure 3. Mean confusion matrices on the test subset (five seeds)", fontweight="bold", y=1.0)
fig.text(0.5, -0.01, "Cell values: mean count (percentage of that actual class). Colour shows the percentage within each row.",
         ha="center", fontsize=8.5, style="italic")
fig.tight_layout()
save(fig, "figure3_confusion_matrices.png")

# %% [markdown]
# ## Figure 4 - Effect of undersampling on precision, recall and F1-score (RQ2)

# %%
fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.9), sharey=True)
rng = np.random.default_rng(0)
for ax, m in zip(axes, [LR, RF]):
    x = np.arange(3)
    for j, t in enumerate([O, U]):
        means = [mean_sd(m, t, k)[0] for k, _ in metrics]
        sds = [mean_sd(m, t, k)[1] for k, _ in metrics]
        off = (j - 0.5) * 0.34
        ax.bar(x + off, means, 0.32, yerr=sds, capsize=3, color=COL[t], alpha=0.85,
               label=f"{TLAB[t]} training data", error_kw={"elinewidth": 1})
        for i, (k, _) in enumerate(metrics):                     # the five individual seeds
            vals = sub(m, t)[k].values
            ax.scatter(i + off + rng.uniform(-0.06, 0.06, len(vals)), vals, s=9, color="black", zorder=3)
        for i, (xi, v) in enumerate(zip(x + off, means)):
            top = max(v + sds[i], sub(m, t)[metrics[i][0]].max())
            ax.text(xi, top + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in metrics])
    ax.set_ylim(0, 1.15)
    ax.set_title(m)
    ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)
axes[0].set_ylabel("Fraud-class score")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=2, loc="lower center", frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Figure 4. Effect of undersampling (mean ± SD; dots = individual seeds)", fontweight="bold")
fig.tight_layout()
save(fig, "figure4_undersampling_effect.png")

# %% [markdown]
# ## Figure 5 - What undersampling did to the errors (RQ2)

# %%
fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.9))
for ax, (k, title, ylab) in zip(axes, [("FP", "False alarms (false positives)", "Mean count per test subset (log scale)"),
                                      ("FN", "Missed frauds (false negatives)", "Mean count per test subset")]):
    x = np.arange(2)
    for j, t in enumerate([O, U]):
        vals = [sub(m, t)[k].mean() for m in (LR, RF)]
        bars = ax.bar(x + (j - 0.5) * 0.36, vals, 0.34, color=COL[t], label=f"{TLAB[t]} training data")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * (1.12 if k == "FP" else 1) + (0 if k == "FP" else 0.8),
                    f"{v:,.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([LR, RF])
    ax.set_title(title, fontsize=10.5); ax.set_ylabel(ylab)
    if k == "FP":
        ax.set_yscale("log"); ax.set_ylim(1, 1e4)
    else:
        ax.set_ylim(0, 45)
    ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)
axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
fig.suptitle("Figure 5. Undersampling: fewer missed frauds, far more false alarms", fontweight="bold")
fig.tight_layout()
save(fig, "figure5_error_counts.png")

# %% [markdown]
# ## Figure 6 - Why accuracy alone is misleading (RQ3)

# %%
labels = ["Trivial\n(all legitimate)"] + [cfg_label(m, t) for m, t in CONFIGS]
acc = [trivial_acc] + [mean_sd(m, t, "accuracy")[0] for m, t in CONFIGS]
f1v = [0.0] + [mean_sd(m, t, "f1")[0] for m, t in CONFIGS]
colors = ["#7f7f7f"] + [COL_M[m] for m, t in CONFIGS]
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
x = np.arange(len(labels))
b1 = axes[0].bar(x, acc, color=colors)
axes[0].set_ylim(0.96, 1.002)
axes[0].set_title("Accuracy")
axes[0].set_ylabel("Mean score (axis starts at 0.96)")
for b, v in zip(b1, acc):
    axes[0].text(b.get_x() + b.get_width() / 2, v + 0.0006, f"{v:.4f}", ha="center", fontsize=7.8)
b2 = axes[1].bar(x, f1v, color=colors)
axes[1].set_ylim(0, 1.0)
axes[1].set_title("F1-score (fraud class)")
axes[1].set_ylabel("Mean score (axis starts at 0)")
for b, v in zip(b2, f1v):
    axes[1].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=7.8)
for ax in axes:
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.6)
    ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)
axes[0].axhline(trivial_acc, color="#7f7f7f", linestyle="--", linewidth=1)
fig.suptitle("Figure 6. Accuracy vs F1-score: the trivial classifier scores well on accuracy only", fontweight="bold")
fig.tight_layout()
save(fig, "figure6_accuracy_vs_f1.png")

# %% [markdown]
# ## Figure 7 - Logistic Regression vs Random Forest by seed (RQ4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.9), sharey=True)
for ax, t in zip(axes, [O, U]):
    for i, m in enumerate([LR, RF]):
        vals = sub(m, t).f1.values
        ax.scatter(np.full(len(vals), i) + np.linspace(-0.08, 0.08, len(vals)), vals, color=COL_M[m], s=28, zorder=3)
        mu, sd = vals.mean(), vals.std(ddof=1)
        ax.errorbar(i, mu, yerr=sd, color="black", capsize=6, linewidth=1.6, marker="_", markersize=22, zorder=4)
        ax.text(i + 0.14, mu, f"{mu:.3f}\n± {sd:.3f}", va="center", fontsize=8.5)
    lr_f, rf_f = sub(LR, t).f1, sub(RF, t).f1
    diff = rf_f.mean() - lr_f.mean()
    big = max(lr_f.std(ddof=1), rf_f.std(ddof=1))
    verdict = "difference exceeds the larger SD" if abs(diff) > big else "difference is within the larger SD"
    ax.set_title(f"{TLAB[t].capitalize()} training data", fontsize=10.5)
    ax.text(0.5, 0.96, f"RF − LR = {diff:+.3f}; larger SD = {big:.3f}\n({verdict})", transform=ax.transAxes,
            ha="center", va="top", fontsize=8.8, style="italic")
    ax.set_xticks([0, 1]); ax.set_xticklabels([LR, RF])
    ax.set_xlim(-0.5, 1.7)
    ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)
axes[0].set_ylabel("F1-score (fraud class)")
axes[0].set_ylim(0, 1.25)
axes[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
fig.suptitle("Figure 7. F1-score of each model across the five seeds (dots = seeds; bar = mean ± SD)", fontweight="bold")
fig.tight_layout()
save(fig, "figure7_model_comparison.png")

# %% [markdown]
# ## Done
# Seven PNG files (300 dpi) are in the "figures" folder. Insert them in Word with Insert > Pictures.

# %%
print("\nAll figures saved in:", os.path.abspath(OUT_DIR))
