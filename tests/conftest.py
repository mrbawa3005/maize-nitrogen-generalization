"""Shared test data."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from models import load_learning


@pytest.fixture(scope="session")
def d() -> pd.DataFrame:
    """Learning comparisons, without the sealed country."""
    return load_learning()
