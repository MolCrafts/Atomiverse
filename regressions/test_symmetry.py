"""Moving or turning a system, or renaming equal atoms, changes no physics."""

import pkgutil
from importlib import import_module

import pytest
import symmetry

# Add a module under symmetry/ without a test_ prefix so pytest only collects it here.
# This keeps the pytest node IDs and the reported principle unchanged.
for file in pkgutil.iter_modules(symmetry.__path__, "symmetry."):
    pytest.register_assert_rewrite(file.name)
    module = import_module(file.name)
    for name, value in vars(module).items():
        if name.startswith("test_"):
            if name in globals():
                raise ValueError(f"Duplicate symmetry test {name} in {file.name}")
            # This file owns the tests, including when pytest excludes imported tests.
            value.__module__ = __name__
            globals()[name] = value
