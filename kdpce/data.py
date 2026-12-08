"""Dataset loading and splitting. All files are cached in ./data.

* MAGIC Gamma Telescope (OpenML 1120; UCI 159, doi:10.24432/C52C8B):
  19,020 Monte-Carlo simulated air-shower images of a Cherenkov telescope,
  10 continuous image-moment features, gamma (signal) vs hadron (background).
  Stratified random 60/20/20 split.

* UCI HAR, Human Activity Recognition Using Smartphones (UCI 240,
  doi:10.24432/C54S4K): 561 time/frequency-domain features of smartphone
  accelerometer and gyroscope windows from 30 subjects. We use the hard binary
  task STANDING (1) vs SITTING (0) -- 3,683 windows. The split is by *subject*:
  UCI's official 9 test subjects form the test set and the 21 training
  subjects are split by subject into train/validation (GroupShuffleSplit), so
  no person appears in both training and test data (consecutive windows
  overlap by 50%, so a random split would leak).

* Musk v2 (OpenML 1116; UCI 75, doi:10.24432/C51608): kept for reference
  only. With a molecule-grouped split (102 molecules, ~20 in the test set) the
  teacher is at chance level (test AUC ~0.51), so it is not used in the report.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import GroupShuffleSplit, train_test_split

DATA_HOME = Path(__file__).resolve().parents[1] / "data"
HAR_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"

SPECS = {
    "magic": dict(
        data_id=1120, positive="g", group_col=None, drop=[],
        source="UCI 159 / OpenML 1120 (Bock et al., 2004)",
    ),
    "har": dict(
        loader="uci_har", positive="STANDING", negative="SITTING",
        source="UCI 240 (Anguita et al., 2013), STANDING vs SITTING",
    ),
    "musk": dict(
        data_id=1116, positive="1", group_col="molecule_name",
        drop=["molecule_name", "conformation_name"],
        parser="liac-arff",  # the pandas ARFF parser fails on its integer-coded nominals
        source="UCI 75 / OpenML 1116 (Dietterich et al., 1997)",
    ),
}


@dataclass
class Dataset:
    name: str
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list
    source: str

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]

    def summary(self) -> dict:
        n = len(self.y_train) + len(self.y_val) + len(self.y_test)
        return dict(
            name=self.name, source=self.source, n_samples=n, n_features=self.n_features,
            n_train=len(self.y_train), n_val=len(self.y_val), n_test=len(self.y_test),
            positive_rate=float(np.mean(np.r_[self.y_train, self.y_val, self.y_test])),
            positive_rate_test=float(np.mean(self.y_test)),
        )


def _clean_name(c: str) -> str:
    return str(c).strip().rstrip(":")


# ---------------------------------------------------------------------------
def _load_openml(spec):
    bunch = fetch_openml(data_id=spec["data_id"], as_frame=True,
                         data_home=str(DATA_HOME), parser=spec.get("parser", "auto"))
    df = bunch.frame.copy()
    target = bunch.target_names[0] if bunch.target_names else bunch.target.name
    labels = df[target].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    if spec["positive"] not in set(labels):
        raise ValueError(f"positive class {spec['positive']!r} not in {set(labels)}")
    y = (labels == spec["positive"]).astype(int).to_numpy()
    groups = None
    if spec.get("group_col") and spec["group_col"] in df.columns:
        groups = df[spec["group_col"]].astype(str).to_numpy()
    X = df.drop(columns=[target] + [c for c in spec["drop"] if c in df.columns])
    X = X.apply(pd.to_numeric, errors="raise").astype(float)
    return X, y, groups, None


def _load_uci_har(spec):
    path = DATA_HOME / "uci_har" / "har.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HAR_URL, path)
    inner = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(path).read("UCI HAR Dataset.zip")))

    def read(name, **kw):
        return pd.read_csv(io.BytesIO(inner.read(f"UCI HAR Dataset/{name}")), sep=r"\s+", header=None, **kw)

    feats = read("features.txt")[1].tolist()
    # a few feature names are duplicated in the original file -> make unique
    seen, names = {}, []
    for f in feats:
        seen[f] = seen.get(f, 0) + 1
        names.append(f if seen[f] == 1 else f"{f}#{seen[f]}")
    labels = dict(read("activity_labels.txt").to_numpy())
    parts = []
    for split in ["train", "test"]:
        X = read(f"{split}/X_{split}.txt")
        X.columns = names
        act = read(f"{split}/y_{split}.txt")[0].map(labels)
        subj = read(f"{split}/subject_{split}.txt")[0]
        parts.append((X, act, subj, np.full(len(X), split == "test")))
    X = pd.concat([p[0] for p in parts], ignore_index=True)
    act = pd.concat([p[1] for p in parts], ignore_index=True)
    subj = pd.concat([p[2] for p in parts], ignore_index=True).to_numpy()
    is_test = np.concatenate([p[3] for p in parts])
    keep = act.isin([spec["positive"], spec["negative"]]).to_numpy()
    y = (act[keep] == spec["positive"]).astype(int).to_numpy()
    return X[keep].reset_index(drop=True), y, subj[keep].astype(str), is_test[keep]


# ---------------------------------------------------------------------------
def load(name: str, seed: int = 0) -> Dataset:
    spec = SPECS[name]
    X, y, groups, test_mask = (_load_uci_har if spec.get("loader") == "uci_har" else _load_openml)(spec)
    X = X.loc[:, X.nunique() > 1]  # drop constant columns
    names = [_clean_name(c) for c in X.columns]
    X = X.to_numpy(dtype=float)
    idx = np.arange(len(y))

    if test_mask is not None:  # predefined (subject-wise) test set
        tr_val, te = idx[~test_mask], idx[test_mask]
    elif groups is not None:
        tr_val, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(X, y, groups))
    else:
        tr_val, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)

    if groups is not None:
        tr, va = next(GroupShuffleSplit(1, test_size=0.25, random_state=seed)
                      .split(X[tr_val], y[tr_val], groups[tr_val]))
        tr, va = tr_val[tr], tr_val[va]
    else:
        tr, va = train_test_split(tr_val, test_size=0.25, stratify=y[tr_val], random_state=seed)

    return Dataset(name, X[tr], X[va], X[te], y[tr], y[va], y[te], names, spec["source"])
