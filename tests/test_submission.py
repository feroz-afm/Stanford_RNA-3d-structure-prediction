import numpy as np
import pandas as pd

from rnafold.submission import build, columns, models_by_target, to_rows, validate


def _sub():
    models = np.arange(5 * 3 * 3, dtype=float).reshape(5, 3, 3)
    return build(to_rows("R1107", "GGA", models)), models


def test_columns_order():
    assert columns()[:6] == ["ID", "resname", "resid", "x_1", "y_1", "z_1"]
    assert len(columns()) == 18


def test_rows_and_round_trip():
    sub, models = _sub()
    assert sub["ID"].tolist() == ["R1107_1", "R1107_2", "R1107_3"]
    assert np.allclose(models_by_target(sub)["R1107"], models)


def test_validate_ok_and_errors():
    sub, _ = _sub()
    seqs = pd.DataFrame({"target_id": ["R1107"], "sequence": ["GGA"]})
    assert validate(sub, seqs) == []
    bad = sub.copy()
    bad.loc[0, "x_1"] = np.nan
    assert "missing coordinates" in validate(bad, seqs)
    assert any("rows" in p for p in validate(sub.iloc[:2], seqs))
