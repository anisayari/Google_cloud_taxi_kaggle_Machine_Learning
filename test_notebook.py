"""Run the actual notebook offline with a disposable pair of competition CSVs."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

NOTEBOOK = Path(__file__).with_name("Google_Cloud_Taxi_Machine_Learning_Anis_AYARI.ipynb")


class TaxiNotebookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cls.cells = [
            compile("".join(cell["source"]), f"{NOTEBOOK.name}#{i}", "exec")
            for i, cell in enumerate(notebook["cells"]) if cell["cell_type"] == "code"
        ]

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(directory.name)
        Path("input").mkdir()
        i = np.arange(120)
        records = pd.DataFrame({
            "key": [f"{n:04}" for n in i],
            "pickup_longitude": -74.0,
            "pickup_latitude": 40.7,
            "dropoff_longitude": -74 + 0.0007 * i,
            "dropoff_latitude": 40.7 + 0.0004 * i,
            "passenger_count": 1 + i % 4,
            "pickup_datetime": "2021-10-12 17:59:00 UTC",
            "fare_amount": 2.5 + 0.14 * i,
        })
        records = pd.concat([records, records.iloc[30:90]], ignore_index=True)
        self.train = records.astype(object)
        self.test = records.iloc[:4].drop(columns="fare_amount").copy()
        self.test["key"] = ["NA", "NULL", "00017", "clé,4"]
        self.test["pickup_datetime"] = [
            "2025-03-09 06:59:00 UTC", "2025-03-09T07:01:00Z",
            "2025-11-02T05:30:00+00:00", "2025-11-02T06:30:00+00:00",
        ]
        self.env = {}

    def execute(self, count=None):
        self.train.to_csv("input/train.csv", index=False)
        self.test.to_csv("input/test.csv", index=False)
        # Import scikit-learn before applying the native thread limit.
        exec(self.cells[0], self.env)
        with threadpool_limits(limits=1), redirect_stdout(io.StringIO()):
            for cell in self.cells[1:count]:
                exec(cell, self.env)

    def test_end_to_end_preserves_keys_and_isolates_duplicate_features(self):
        self.train.loc[0, "pickup_longitude"] = "missing"
        self.train.loc[1, "fare_amount"] = "bad fare"
        self.train.loc[2, "passenger_count"] = "invalid"
        self.test.loc[1, "pickup_latitude"] = 92
        self.execute()
        result = pd.read_csv("submission.csv", dtype={"key": str}, keep_default_na=False)
        self.assertEqual(list(result.columns), ["key", "fare_amount"])
        self.assertEqual(result["key"].tolist(), self.test["key"].tolist())
        self.assertTrue(np.isfinite(result["fare_amount"]).all())
        self.assertTrue((result["fare_amount"] >= 0).all())
        self.assertEqual(len(self.env["X"]), 178)
        self.assertLess(self.env["rmse"], self.env["baseline"])
        training, validation = [
            set(pd.util.hash_pandas_object(self.env[key], index=False))
            for key in ("X_train", "X_valid")
        ]
        self.assertTrue(training.isdisjoint(validation))
        self.assertEqual(len(training | validation), 118)
        features = self.env["features"](self.env["test_df"])
        self.assertEqual(features.hour.tolist(), [1, 3, 1, 1])
        self.assertTrue(np.isnan(features.loc[1, "grid_km"]))

    def test_grid_distance_uses_short_arc_and_unknown_time_remains_missing(self):
        self.execute(4)
        sample = self.test.copy()
        sample["pickup_latitude"] = sample["dropoff_latitude"] = 0.0
        sample["pickup_longitude"] = 179.5
        sample["dropoff_longitude"] = -179.5
        sample["pickup_datetime"] = "not a time"
        values = self.env["features"](sample)
        for column in ("grid_km", "distance_km"):
            np.testing.assert_allclose(values[column], 111.195, atol=0.001)
        self.assertTrue(values["hour"].isna().all())

    def test_invalid_key_or_single_trip_group_does_not_replace_submission(self):
        output = Path("submission.csv")
        output.write_text("previous")
        for key in (" ", "NA"):
            self.test.loc[1, "key"] = key
            with self.assertRaisesRegex(ValueError, "Test keys"):
                self.execute()
        self.test.loc[1, "key"] = "another"
        self.train = self.train.iloc[[0, 0, 0]]
        with self.assertRaisesRegex(ValueError, "distinct trips"):
            self.execute()
        self.assertEqual(output.read_text(), "previous")

    def test_invalid_prediction_or_failed_write_is_recoverable(self):
        self.execute()
        output = Path("submission.csv")
        original = output.read_bytes()
        write = self.env["write_submission"]
        keys = self.test["key"]
        with self.assertRaises(ValueError):
            write(keys, np.array([3, np.nan, 5, 6]), output)
        with self.assertRaises(ValueError):
            write(keys, np.ones(4), Path("input/train.csv"))
        with patch("os.replace", side_effect=OSError("interrupted")), self.assertRaises(OSError):
            write(keys, np.ones(4), output)
        self.assertEqual(output.read_bytes(), original)
        self.assertEqual(set(Path(".").iterdir()), {output, Path("input")})


if __name__ == "__main__":
    unittest.main()
