"""Frozen experiment inputs and disease-disjoint label matrices."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RUNS = ROOT / 'outputs/runs'
REFERENCE_SPLITS = DATA / 'splits/reference.json'
REPEATED_SPLITS = tuple(sorted((DATA / 'splits').glob('repeat_*.json')))
EXTERNAL = DATA / 'external/drugmechdb_pairs.csv'


class Data:
    def __init__(self):
        base = DATA / "labels"
        candidates = pd.read_csv(base / "compound_disease_nodes.tsv", sep="\t")
        self.compounds = sorted(candidates.loc[candidates.kind == "Compound", "id"])
        pairs = pd.read_csv(base / "ctd_positive_pairs.tsv", sep="\t")
        assert not pairs.duplicated(["source", "target"]).any()
        self.diseases = sorted(pairs.target.unique())
        self.c_index = {x: i for i, x in enumerate(self.compounds)}
        self.d_index = {x: i for i, x in enumerate(self.diseases)}
        self.labels = np.zeros((len(self.diseases), len(self.compounds)), dtype=np.int8)
        for c, d in zip(pairs.source, pairs.target):
            self.labels[self.d_index[d], self.c_index[c]] = 1
        assert self.labels.sum() == len(pairs) == 755
        assert len(self.diseases) == 77 and len(self.compounds) == 1552

    def disease_indices(self, ids):
        return np.array([self.d_index[x] for x in ids], dtype=np.int64)

    def training(self, split):
        rng = np.random.default_rng(20261101 + split["fold"])
        cs, ds, labels = [], [], []
        for d in self.disease_indices(split["train"]):
            positive = np.flatnonzero(self.labels[d])
            unlabelled = np.flatnonzero(self.labels[d] == 0)
            count = 5 * len(positive)
            assert count <= len(unlabelled)
            negative = rng.choice(unlabelled, count, replace=False)
            selected = np.r_[positive, negative]
            cs.extend(selected)
            ds.extend([d] * len(selected))
            labels.extend([1] * len(positive) + [0] * len(negative))
        cs, ds, labels = np.array(cs), np.array(ds), np.array(labels, dtype=np.float32)
        assert set(ds) <= set(self.disease_indices(split["train"]))
        assert np.array_equal(self.labels[ds, cs], labels)
        assert len(np.unique(np.stack([cs, ds], axis=1), axis=0)) == len(cs)
        return cs, ds, labels
