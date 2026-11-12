# Credit Card Fraud Detection: Logistic Regression vs Random Forest

A comparative experiment on the Credit Card Fraud Detection dataset (ULB / Worldline), carried out for the
*Technical Writing and Presentation Skills* (BSI-323) course, Department of Software Engineering,
UET Peshawar, Abbottabad Campus.

The project compares two classifiers on a highly imbalanced fraud dataset, with and without random undersampling of
the training data, and reports the results over five random seeds.

## Research questions

1. How effectively can Logistic Regression and Random Forest detect fraudulent transactions?
2. How does class imbalance affect performance, and does random undersampling of the training data help?
3. Which metric (precision, recall or F1-score) is most appropriate, and why is accuracy alone misleading?
4. Which model achieves the better balance between recall and precision?

## Dataset

284,807 anonymised European card transactions from September 2013, of which 492 (0.173%) are fraudulent.
The features `V1` to `V28` are PCA components; `Time`, `Amount` and `Class` are the original columns.

The data file is **not included** in this repository because of its size. Download `creditcard.csv` from Kaggle and
place it in the project folder:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## Method

- Stratified 80/20 train-test split carried out **before** any preprocessing, to prevent data leakage
- `Time` and `Amount` standardised with a scaler fitted on the training set only
- Random undersampling applied to the training set only; the test set stays in its natural, imbalanced state
- Logistic Regression (`max_iter=1000`) and Random Forest (100 trees), both with default settings otherwise
- Each model trained on the original and on the undersampled training set
- Five random seeds (42 to 46): 2 models x 2 training sets x 5 seeds = 20 runs
- Fraud-class precision, recall and F1-score reported as mean ± SD (sample standard deviation), with accuracy alongside

## Results (mean over five seeds)

| Model | Training data | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | Original | 0.833 | 0.631 | 0.716 |
| Logistic Regression | Undersampled | 0.053 | 0.916 | 0.101 |
| Random Forest | Original | 0.929 | 0.776 | 0.844 |
| Random Forest | Undersampled | 0.064 | 0.902 | 0.119 |

Main findings:

- Undersampling raised recall but caused a very large increase in false alarms. The F1-score fell in all five seeds
  for both models.
- Random Forest had the higher mean F1-score in both conditions, but the difference exceeded the seed-to-seed
  variation only when the models were trained on the original data.
- A classifier that labels every transaction as legitimate scores about 0.998 accuracy with zero recall, so accuracy
  alone is misleading on this dataset.

![Fraud-class performance by configuration](figures/figure2_performance_by_configuration.png)

![Accuracy compared with F1-score](figures/figure6_accuracy_vs_f1.png)

All results are in `results_per_seed.csv` (one row per run) and `results_for_report.json`.

## Repository contents

| File / folder | Purpose |
|---|---|
| `fraud_main_experiment.py` | Runs the full experiment (20 runs) and saves the results |
| `fraud_results_figures.py` | Draws the result figures from `results_per_seed.csv` |
| `fraud.ipynb` | Notebook with the pilot run on a 10% subset of the data |
| `results_per_seed.csv` | Results of every individual run |
| `results_for_report.json` | The same results plus dataset and split details |
| `figures/` | Generated charts |

## How to run

```bash
pip install pandas scikit-learn matplotlib numpy
python fraud_main_experiment.py     # about 5-15 minutes; needs creditcard.csv in the same folder
python fraud_results_figures.py     # draws the figures into ./figures
```

## Limitations

- Anonymised PCA features, so findings cannot be explained in terms of real transaction characteristics
- A two-day dataset from 2013, which may not reflect current fraud patterns
- About 98 frauds per test set, so each missed fraud changes recall by about one percentage point
- A random (not time-based) split, and 1,081 duplicate rows in the data that may appear in both subsets
- Default hyperparameters and a 0.5 decision threshold; only two algorithms compared

## Credit

Dataset: Machine Learning Group, Université Libre de Bruxelles (2016). *Credit Card Fraud Detection* [Data set]. Kaggle.

Author: Muhammad Mubashir Hassan
