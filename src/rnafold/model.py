"""Fine-tuned RibonanzaNet with a linear C1' coordinate head (as in the notebook)."""
from __future__ import annotations

import sys

from .config import Config


def load_yaml_config(path):
    import yaml

    class _Cfg:
        def __init__(self, **entries):
            self.__dict__.update(entries)
            self.entries = entries

    with open(path) as fh:
        return _Cfg(**yaml.safe_load(fh))
