# Ames Housing — SalePrice Prediction (ML Assignment)

Mansoura University (NMU) — Faculty of Computer Science & Engineering — Machine Learning course.

**Deliverable:** [`LastName_FirstName_Ames_Housing_ML.ipynb`](LastName_FirstName_Ames_Housing_ML.ipynb). It is already executed, so GitHub shows every output. An HTML copy is also included (`LastName_FirstName_Ames_Housing_ML.html`).

A leakage-free scikit-learn pipeline (`Pipeline` + `ColumnTransformer` + `TransformedTargetRegressor` on `log1p(SalePrice)`) that compares **SVR** with **Ridge**, **Lasso** and **Elastic Net**. HistGradientBoosting is included as a non-linear reference and a median `DummyRegressor` as the baseline.

## Results (held-out test set, USD)

| Model | Test MAE | Test RMSE | Test R² | CV RMSE (5-fold) | Diagnosis |
|---|---|---|---|---|---|
| **SVR (tuned)** | **$11,970** | **$16,769** | **0.9374** | **$21,051** | best; mild variance |
| Elastic Net | $12,969 | $18,125 | 0.9269 | $22,578 | good generalisation |
| Lasso | $13,093 | $18,163 | 0.9266 | $22,760 | good generalisation |
| Ridge | $13,055 | $18,311 | 0.9254 | $22,552 | good generalisation |
| HistGradientBoosting | $14,304 | $19,493 | 0.9154 | $24,197 | over-fitting |
| SVR (default) | $15,090 | $24,101 | 0.8707 | $32,261 | over-fitting |
| Dummy (median) | $51,491 | $68,272 | −0.04 | $83,656 | under-fitting |

## Run it

```bash
pip install -r requirements.txt
jupyter notebook LastName_FirstName_Ames_Housing_ML.ipynb   # Kernel -> Restart & Run All (~4 min)
```

`data/train.csv` is Kaggle's *House Prices – Advanced Regression Techniques* `train.csv` (1,460 rows). If the file is missing, the notebook falls back to `sklearn.datasets.fetch_openml(name="house_prices")`.

> Rename the notebook to your own `LastName_FirstName_Ames_Housing_ML.ipynb` and put your name in its first cell before you submit.
