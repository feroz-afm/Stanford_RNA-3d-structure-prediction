from rnafold.config import FINETUNE_REFERENCE, Config


def test_defaults_match_notebook():
    c = Config()
    assert (c.n_models, c.n_dropout_samples, c.dropout) == (5, 4, 0.2)
    assert str(c.config_path).endswith("configs/pairwise.yaml")


def test_reference_finetune_config():
    assert FINETUNE_REFERENCE["learning_rate"] == 1e-5 and FINETUNE_REFERENCE["epochs"] == 10
