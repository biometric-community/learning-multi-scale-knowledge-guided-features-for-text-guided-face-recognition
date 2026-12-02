"""Every module in the tgfr package imports.

A module that fails only because a third-party dependency is not installed is skipped,
not failed. A broken import inside the package itself always fails.
"""

from __future__ import annotations

import importlib

import pytest

PACKAGE = "tgfr"
MODULES = [
    "tgfr.eval",
    "tgfr.plot_style",
    "tgfr.predict",
    "tgfr.report",
    "tgfr.train",
    "tgfr.data.celeba",
    "tgfr.data.pairs",
    "tgfr.losses.align",
    "tgfr.models.tgfr_net",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] == PACKAGE:
            raise
        pytest.skip(f"missing third-party dependency: {exc.name}")
