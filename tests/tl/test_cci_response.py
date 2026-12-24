"""Receiver-response LR scores on a toy grid with a knocked-out region."""

import unittest

import numpy as np
import pandas as pd
from anndata import AnnData

from stlearn.tl.cci import LRPairs, run_response, signature_overlap


def _toy(seed: int = 0) -> AnnData:
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(20), np.arange(20))
    xy = np.c_[gx.ravel(), gy.ravel()].astype(float)
    n = len(xy)
    genes = ["Lig", "Rec", "T1", "T2", "T3", "T4", "Other"]
    x = rng.normal(0, 0.3, (n, len(genes)))
    knockout = xy[:, 0] >= 10
    x[:, 0] += 1.0  # ligand everywhere
    x[:, 1] += 1.0  # receptor mRNA everywhere (knockout leaves it)
    x[~knockout, 2:6] += 1.5  # targets induced only where signalling works
    ad = AnnData(x, obs=pd.DataFrame(index=[f"s{i}" for i in range(n)]))
    ad.var_names = genes
    ad.obsm["spatial"] = xy
    ad.obs["knockout"] = knockout
    return ad


SIG = {
    "Lig": pd.Series({"T1": 3.0, "T2": 2.0, "T3": 1.0, "T4": 1.0, "Rec": 5.0}),
    "Lig2": pd.Series({"T1": 3.0, "T2": 2.0, "Other": 1.0}),
}
LRS = LRPairs(pd.DataFrame({"ligand": ["Lig"], "receptor": ["Rec"]}), species="mouse")


class TestResponse(unittest.TestCase):
    def test_response_drops_in_knockout(self):
        ad = run_response(_toy(), LRS, SIG)
        r = ad.obsm["lr_response_response"]["Lig_Rec"]
        ko = ad.obs.knockout.to_numpy()
        self.assertGreater(r[~ko].mean() - r[ko].mean(), 1.0)
        c = ad.obsm["lr_response_combined"]["Lig_Rec"]
        self.assertGreater(c[~ko].mean(), c[ko].mean())

    def test_receptor_left_out_of_signature(self):
        ad = run_response(_toy(), LRS, SIG)
        self.assertEqual(ad.uns["lr_response"]["pairs"].loc["Lig_Rec", "n_genes"], 4)

    def test_overlap(self):
        o = signature_overlap(SIG)
        self.assertAlmostEqual(o.loc["Lig", "Lig"], 1.0)
        self.assertAlmostEqual(o.loc["Lig", "Lig2"], 2 / 6)

    def test_no_pairs(self):
        with self.assertRaises(ValueError):
            run_response(_toy(), LRS, {"Nope": pd.Series({"T1": 1.0})})
