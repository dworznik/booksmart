"""Shared services for the script tests."""

import pytest
from fake_services import FakeServices, Model


@pytest.fixture
def services() -> FakeServices:
    """A vendor that agrees with the tables in ``test_limits_drift``."""
    return FakeServices(
        models={"model-a": Model(efforts=("low", "high"))},
        embeddings={"gemini-embedding-001": 3072},
    )
