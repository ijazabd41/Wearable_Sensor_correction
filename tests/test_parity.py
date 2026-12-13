"""Use only the trusted project notebook and checkpoint/pickle files."""

import copy
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import f1_score
from scripts import evaluate as ev
from scripts.train_from_npz import train
from wearable_sensor_correction.correction import (
    CorrectionThresholds,
    rank_candidates,
    search_correction,
)

ROOT = Path(__file__).resolve().parents[1]
cells = json.loads(
    (ROOT / "notebooks/DeepLearningProject.ipynb").read_text(encoding="utf8")
)["cells"]
source = ["".join(c["source"]) for c in cells]


def reference():
    scope = dict(globals(), dev_=torch.device("cpu"))
    # No Colab setup, downloads, or experiment loops.
    code = source[3].split("# 24 proper")[1].split("\nresults =")[0]
    exec("# 24 proper" + code.replace("range(200)", "range(2)"), scope)
    exec(source[4].split("def draw(")[0], scope)
    exec("def decide" + source[9].split("def decide")[1].split("def pools")[0], scope)
    scope["six"] = ev.six
    return scope


class Parity(unittest.TestCase):
    def test_mismatch_cap_uses_fit(self):
        w = np.zeros((5, 50, 6))
        B = np.zeros((27, 1))
        weights = np.ones(1)
        costs = [(x, weights) for x in [10, 1] + [3] * 22]
        prefix = "wearable_sensor_correction.correction."
        with (
            patch(prefix + "_costs", return_value=(ev.Rn, costs)),
            patch(prefix + "fit_mixture", side_effect=[(weights, 20), (weights, 12)]),
        ):
            d = search_correction(
                w, w, B, np.ones(27), CorrectionThresholds(0, 0, 0, 2)
            )
        self.assertEqual(d.candidate_index, 1)
        self.assertEqual(d.verification_cost, 12)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_training(self):
        ref = reference()
        np.testing.assert_array_equal(ev.Rn, ref["R"].numpy())
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("torch.cuda.is_available", return_value=False),
        ):
            root = Path(tmp)
            F = {"dsads": [dict(train=[1], dev=[2], test=[3])]}
            ref.update(SRC=root, CK=root, F=F)
            data = root / "dsads.npz"
            rng = np.random.default_rng(12)
            x = rng.normal(size=(160, 50, 6)).astype("f")
            y = np.arange(160) % 3
            y[130:145] %= 2
            np.savez(data, X=x, y=y, subject=np.repeat([1, 2, 3], [130, 15, 15]))
            for kind in ("plain", "invariant", "rotaug"):
                rows = ref["run"]("dsads", 0, 2, kind)
                out = root / (kind + ".pt")
                actual = train("dsads", 0, 2, kind, data, F, out, epochs=2)
                self.assertEqual(rows, actual)
                a = torch.load(root / f"dsads_f0_s2_{kind}.pt", weights_only=False)
                b = torch.load(out, weights_only=False)
                for key in ("state", "mean", "std"):
                    torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)

    def test_decisions(self):
        ref = reference()
        rng = np.random.default_rng(3)
        X = rng.normal(size=(60, 50, 6)) + np.arange(6)
        src = ref["source"](*ref["moments"](X), np.arange(60) % 3, np.ones(60), [1], 3)
        D = 1 / np.sqrt(src["var"] + 0.1 * np.median(src["var"]))
        for Q in ev.Rn:
            args = ("mixture", X[:10], X[10:15], Q, D, src)
            expected = ref["decide"](*args)
            self.assertFalse(expected["failed"])
            self.assertEqual(expected, ev.decide(*args))
            turned = X @ ev.six(Q).T
            decision = search_correction(
                turned[:10],
                turned[10:15],
                src["B"],
                1 / D,
                CorrectionThresholds(0, 0, -np.inf, np.inf),
            )
            self.assertEqual(decision.candidate_index, expected["best"])
            self.assertAlmostEqual(decision.fit_cost, expected["res"])
        self.assertEqual(rank_candidates(np.array([10, 1, 1.0000001]))[0], 0)
        self.assertAlmostEqual(rank_candidates(np.array([10, 1, 3]))[2], 0.2)
        with patch(
            "wearable_sensor_correction.correction.nnls", side_effect=RuntimeError
        ):
            self.assertFalse(
                search_correction(X[:10], X[10:], src["B"], 1 / D).accepted
            )

    def test_checkpoint_logits(self):
        ref = reference()
        files = list((ROOT / "checkpoints").glob("*.pt"))
        self.assertTrue(files)
        for file in files:
            ds, _, _, kind = file.stem.split("_")
            c = torch.load(file, map_location="cpu", weights_only=False)
            channels = 8 if kind == "invariant" else 6
            x = torch.randn(3, 50 if ds == "dsads" else 100, 6)
            lags = (1, 3, 5) if ds == "dsads" else (1, 5, 10)
            outputs = []
            for cnn, features in [
                (ev.CNN, ev.invariant),
                (ref["CNN"], ref["invariant"]),
            ]:
                model = cnn(channels, c["n"]).eval()
                model.load_state_dict(c["state"])
                v = features(x, lags) if channels == 8 else x
                with torch.no_grad():
                    outputs.append(model((v - c["mean"]) / c["std"]))
            torch.testing.assert_close(*outputs, rtol=0, atol=0)

    def test_saved_fold_replay(self):
        files = sorted((ROOT / "results/final_eval").glob("*.pkl"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ev.aggregate(files, root)
            other = root / "reference"
            other.mkdir()
            code = source[9][source[9].index("res = pd.concat") :].split(
                "# calibration memory"
            )[0]
            exec(
                code,
                dict(
                    np=np, pd=pd, parts=[pd.read_pickle(p) for p in files], OUTD=other
                ),
            )
            for name in (
                "ci",
                "episodes",
                "summary",
                "sensitivity",
                "per_class_recall",
            ):
                self.assertEqual(
                    (root / (name + ".csv")).read_bytes(),
                    (other / (name + ".csv")).read_bytes(),
                )
            print(
                "Replayed",
                len(pd.read_csv(root / "episodes.csv")),
                "records from",
                len(files),
                "folds",
            )

    def test_final_episodes(self):
        ref = reference()
        exec(
            source[4][source[4].index("METHODS =") : source[4].index("final = []")], ref
        )
        exec("def draw_n" + source[7].split("def draw_n")[1].split("\ndef ")[0], ref)
        code = source[9].split("I3 = ")[1].split("\nfor ds in")[0]
        ref["Rotation"] = ev.Rotation
        exec("I3 = " + code, ref)
        rng = np.random.default_rng(55)
        y = np.repeat([0, 1, 2], 32)
        sub = np.ones(len(y), dtype=int)
        X = rng.normal(size=(len(y), 50, 6)).astype("f")
        src = ev.source(*ev.moments(X), y, sub, [1], 3)
        models = {}
        for kind in ("plain", "invariant", "rotaug"):
            n = 8 if kind == "invariant" else 6
            models[kind] = [(ev.CNN(n, 3).eval(), torch.zeros(n), torch.ones(n))]
        thresholds = {k: (0.1, (0, 0, 0, np.inf)) for k in ev.METHODS}
        args = (
            "dsads",
            0,
            1,
            (X, y, sub, np.arange(len(y))),
            src,
            models,
            (1, 3, 5),
            3,
            "ideal",
            thresholds,
        )
        with patch.object(ev, "dev_", torch.device("cpu")):
            x, rx = ev.run_subject(*args)
            y, ry = ref["run_subject"](*args)
        self.assertEqual(len(x), 640)
        pd.testing.assert_frame_equal(
            pd.DataFrame(x), pd.DataFrame(y), check_exact=True
        )
        pd.testing.assert_frame_equal(pd.concat(rx), pd.concat(ry), check_exact=True)
