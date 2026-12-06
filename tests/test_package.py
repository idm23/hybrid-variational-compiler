"""The package installs and imports."""

from importlib.metadata import version

import hybrid_variational_compiler


def test_version_matches_the_installed_distribution() -> None:
    assert hybrid_variational_compiler.__version__ == version("hybrid-variational-compiler")
