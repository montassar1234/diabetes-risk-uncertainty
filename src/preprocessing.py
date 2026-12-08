from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
URL = "https://openml.org/data/v1/download/37/diabetes.arff"
SHA256 = "4eddd5b2b64679e8888348e306520a393d6a28e1ddc9643cfb76fc5d912d6d40"
FEATURES = ["Grossesses", "Glucose", "Pression", "Triceps", "Insuline", "IMC", "Pedigree", "Âge"]
INVALID_ZERO = ["Glucose", "Pression", "Triceps", "Insuline", "IMC"]


def load_data():
    path = ROOT / "data" / "diabetes.arff"
    if not path.exists():
        with urlopen(URL, timeout=60) as response:
            payload = response.read()
        if sha256(payload).hexdigest() != SHA256:
            raise ValueError("Empreinte de la source inattendue")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(payload)
    if sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Le fichier local diffère de la version de référence")
    records, _ = arff.loadarff(path)
    df = pd.DataFrame(records)
    labels = df.pop("class").map({b"tested_positive": 1, b"tested_negative": 0})
    if labels.isna().any():
        raise ValueError("Classe inconnue")
    df.columns = FEATURES
    df.index.name = "id"
    return df, labels.astype(int)


def clean(raw):
    X = raw.copy()
    X[INVALID_ZERO] = X[INVALID_ZERO].replace(0, np.nan)
    return X


def partitions(y, cfg):
    rest, test = train_test_split(y.index, test_size=cfg["test_fraction"],
                                  stratify=y, random_state=cfg["seed"])
    fraction = cfg["calibration_fraction"] / (1 - cfg["test_fraction"])
    train, cal = train_test_split(rest, test_size=fraction, stratify=y.loc[rest],
                                  random_state=cfg["seed"] + 1)
    return {name: np.asarray(idx) for name, idx in
            [("train", train), ("cal", cal), ("test", test)]}


def processor():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
