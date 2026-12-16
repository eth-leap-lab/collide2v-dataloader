import os

import pytest

from collide2v.core import EOS_ROOT


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if not os.access(EOS_ROOT, os.R_OK):
        skip = pytest.mark.skip(reason="needs the CERN EOS mount")
        for item in items:
            if "eos" in item.keywords:
                item.add_marker(skip)
