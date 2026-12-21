# Salary prediction with simple linear regression

**Devendra Singh** · Python · pandas · scikit-learn · Matplotlib

How much does a single feature improve predictions over always guessing the training average? In two separate exercises, linear regression reduced mean absolute error by **59.9% for package** and **46.1% for salary** on held-out rows.

[Original notebook](Regression_new_simple.ipynb) · [Evaluation script](evaluate.py) · [Full metrics](metrics.csv)

## Results on unseen rows

| Predictor → target | Train / test | Test R² | MAE | RMSE | Mean baseline MAE |
|---|---:|---:|---:|---:|---:|
| CGPA → package | 159 / 40 | 0.825 | 1.33 | 1.60 | 3.31 |
| Experience → salary | 225 / 75 | 0.673 | 4,101.21 | 5,260.93 | 7,615.74 |

The baseline predicts the training target mean for every test row. The relative improvement is 1 − model MAE / baseline MAE. Each target has its own scale. Neither CSV documents currency or pay period.

![Training observations, test observations, fitted lines and test residuals for both regressions](regression-results.png)

At the same experience level, salaries vary substantially. For example, a prediction based on experience alone cannot distinguish between two people with identical experience. Positive residuals mark underpredictions and negative residuals mark overpredictions.

## Data and split

| File | Rows | Predictor range | Test fraction | Random seed |
|---|---:|---|---:|---:|
| [Synthetic CGPA data](synthetic_cgpa_package_data.csv) | 199 | 4.03–9.92 | 20% | 42 |
| [Experience data](linear_regression_data.csv) | 300 | 1–20 | 25% | 7 |

Both tables contain two numeric columns with no missing values. The CGPA data contains one repeated pair (9.82, 20.0). It was retained to reproduce the original split. No identical pair appears in both train and test sets. The experience table has no duplicate rows.

## How the model works

Each model fits a straight line by minimizing the sum of squared training errors. The slope is the change in the fitted target for a one-unit increase in the predictor. It describes an association in these data.

- Predicted package = 1.916775 × CGPA − 0.315356
- Predicted salary = 1,461.243869 × Experience + 26,045.288508

For example, at Experience = 10 the fitted salary is approximately 40,657.73 in dataset units. Both intercepts describe an input of zero, outside the observed ranges.

For each held-out row, let the residual be the observed value minus its prediction. **MAE** averages absolute residuals. **MSE** averages squared residuals (2.566 for package and 27,677,360.69 for salary). **RMSE** takes the square root of MSE to return to target units. **R²** compares squared errors with variation around the test target mean. It is not a percentage of correct predictions.

## Evaluation correction

The original experience exercise assigns both the second and fourth split outputs to x_test and scores the training rows. Its training R² is 0.772. The companion script keeps the same split and fits on the same rows, but uses separate test features and targets. The held-out R² is 0.673.

```python
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.25, random_state=7
)
model = LinearRegression().fit(x_train, y_train)
test_r2 = model.score(x_test, y_test)
```

## Reproduce

With Python 3.12 in a fresh environment, run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python evaluate.py
```

This regenerates the chart and metrics from the two CSVs. Open the original notebook separately in Jupyter to follow the initial experiments.

## Scope and authorship

I wrote the original notebook independently. The companion evaluation, charts and documentation were developed with AI assistance. The CGPA data is synthetic and the provenance of the experience data is undocumented. These single-split exercises demonstrate regression techniques and cannot establish real-world salary expectations.
