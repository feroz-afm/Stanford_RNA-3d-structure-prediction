import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rnafold.sampling import predict_ensemble  # noqa: E402


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(4, 8)
        self.drop = torch.nn.Dropout(0.5)
        self.head = torch.nn.Linear(8, 3)

    def forward(self, src):
        return self.head(self.drop(self.emb(src)))


def test_shape_and_dropout_diversity():
    torch.manual_seed(0)
    out = predict_ensemble(Toy(), np.array([0, 1, 2, 3, 0]), device="cpu")
    assert out.shape == (5, 5, 3)
    assert not np.allclose(out[0], out[1])  # dropout samples differ


def test_eval_passes_are_deterministic():
    out = predict_ensemble(Toy(), np.array([0, 1, 2]), n_models=3, n_dropout=1, device="cpu")
    assert np.allclose(out[1], out[2])
