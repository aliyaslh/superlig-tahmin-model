import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import tahmin as T  # noqa: E402


@pytest.fixture(scope="session")
def matches():
    return T.load_matches()


@pytest.fixture(scope="session")
def cfg():
    return T.load_config()


@pytest.fixture(scope="session")
def events():
    return T.load_events()
