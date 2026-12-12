# New York City taxi fares

Place the competition files under `input/train.csv` and `input/test.csv`.
Launch the standalone notebook from this directory. Use Python 3.10+ and
pandas 2.0 or later for mixed timestamp support.

```sh
python -m pip install jupyter numpy "pandas>=2" scikit-learn tzdata
jupyter notebook
```

Run all seven cells in order. The first 100,000 rows are used by default.
Adjust `TRAIN_ROWS` to change the sample size. The loader selects only model
inputs and the target or competition key. It checks the header and field
counts in the selected rows before loading them. Duplicate headers or shifted
fields stop the run. Invalid fares and out-of-range
training coordinates are counted and excluded. Test rows with unavailable
features stay in their original positions.

## Validation and submission

The notebook compares validation RMSE in USD to a training-mean baseline.
The split holds out 20% of distinct feature combinations, so identical
predictors stay in the same partition. Numeric equality includes signed zeros
and repeated missing values. The same set of trips in another row order keeps
the same holdout groups. Reordering the source may change the sample when a
row limit is applied. This is a random holdout. Forecasting
future fares would require a chronological evaluation.

After refitting on all retained rows, the notebook writes `submission.csv`
in the original test-key order. Keys such as `00017` and `NA` stay literal.
Missing or duplicate keys stop the run before publication. The output is
replaced only after all predictions are valid and the CSV is written.

`distance_km` measures great-circle distance. `grid_km` adds approximate
north–south and east–west distances as a local street-grid proxy. Neither
feature estimates actual routes. Timestamps are read as text so compact dates
such as `20250220` retain their calendar meaning. Pickup times are converted from UTC to
New York time, including daylight saving transitions. Feature generation
and training require no network access.

## Offline checks

Run `python -m unittest -v` from this directory. The tests execute the notebook
on synthetic trips in temporary directories, without competition files or a
Jupyter server. They cover mixed dates, duplicate groups, malformed values,
distances, literal keys and recovery after a failed export.
