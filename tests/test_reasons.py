"""Chapter 26: a reason that a test can check.

Some lines in this repo are only there because of how a library works today. For those,
a test here shows that the reason still holds. When one fails, that's good news: read
its message, take out the line that it names, and then the test.

The last tests check the rule about warnings in pyproject.toml's `filterwarnings`."""

import subprocess
import sys
import warnings
from importlib.metadata import requires

import pytest
from langchain_core._api.beta_decorator import LangChainBetaWarning
from langchain_core._api.deprecation import LangChainDeprecationWarning
from langgraph.warnings import LangGraphDeprecatedSinceV10, LangGraphDeprecationWarning

STRICT_IMPORT = (
    "import warnings; from langgraph.warnings import LangGraphDeprecationWarning as W; "
    "warnings.simplefilter('error', W); import trustcall"
)


def test_trustcall_still_needs_its_warning_ignored():
    command = [sys.executable, "-c", STRICT_IMPORT]
    run = subprocess.run(command, capture_output=True, text=True)
    assert "Importing Send" in run.stderr, "Good news: delete the ignore, and this test."


def test_langmem_still_forgets_to_ask_for_orjson():
    asked_for = " ".join(requires("langmem"))
    assert "orjson" not in asked_for, "Good news: delete orjson from pyproject.toml, and this test."


@pytest.mark.parametrize(
    "warning",
    [
        LangGraphDeprecatedSinceV10("deprecated in this test"),
        LangChainDeprecationWarning("deprecated in this test"),
    ],
)
def test_a_framework_deprecation_fails_the_test_run(warning):
    with pytest.raises(type(warning)):
        warnings.warn(warning)


def test_a_beta_warning_does_not_fail_the_test_run():
    assert not issubclass(LangChainBetaWarning, LangChainDeprecationWarning)
    with warnings.catch_warnings(record=True):
        warnings.warn("beta in this test", LangChainBetaWarning)


def test_the_dated_ignore_covers_only_the_module_it_names():
    """The real warning: trustcall imports Send from its pre-1.0 path."""
    send = LangGraphDeprecatedSinceV10("Importing Send from langgraph.constants")
    warnings.warn_explicit(send, None, "_base.py", 46, module="trustcall._base")
    with pytest.raises(LangGraphDeprecationWarning):
        warnings.warn_explicit(send, None, "graph.py", 1, module="atlas.graph")
