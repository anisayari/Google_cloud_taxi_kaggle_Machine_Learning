# New York City taxi fares

Place the competition files under `input/train.csv` and `input/test.csv`.
Launch the notebook from this directory after installing Python 3, Jupyter,
NumPy, pandas, scikit-learn and tzdata.

```sh
python -m pip install jupyter numpy pandas scikit-learn tzdata
jupyter notebook
```

Run the cells in order. The first 100,000 rows are used by default. Change
`TRAIN_ROWS` to adjust the sample. The notebook reports a held-out RMSE,
refits on all retained rows and writes `submission.csv` in test-key order.

The distance feature measures the great-circle distance between coordinates.
It does not estimate road travel time. Pickup hours are converted from UTC to
New York time. All feature generation runs offline.
