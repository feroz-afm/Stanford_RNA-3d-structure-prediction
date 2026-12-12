import pandas as pd
import pytest

from rnafold.data import TOKENS, RNADataset, load_labels, tokenize


def test_tokens_match_notebook():
    assert TOKENS == {"A": 0, "C": 1, "G": 2, "U": 3}
    assert tokenize("GGAC").tolist() == [2, 2, 0, 1]


def test_tokenize_rejects_unknown():
    with pytest.raises(ValueError, match="unsupported"):
        tokenize("ACGX")


def test_dataset_items():
    ds = RNADataset(pd.DataFrame({"target_id": ["R1"], "sequence": ["ACGU"]}))
    item = ds[0]
    assert len(ds) == 1 and item["target_id"] == "R1" and list(item["sequence"]) == [0, 1, 2, 3]


def test_load_labels(tmp_path):
    pd.DataFrame({"ID": ["R1_2", "R1_1"], "resid": [2, 1], "x_1": [1.0, 0.0],
                  "y_1": [0.0, 0.0], "z_1": [0.0, 0.0]}).to_csv(
        tmp_path / "validation_labels.csv", index=False)
    labels = load_labels(tmp_path)
    assert labels["R1"][:, 0].tolist() == [0.0, 1.0]
