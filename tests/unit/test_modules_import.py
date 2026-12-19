"""Every shipped module imports: a skeleton or a guarded GPU module cannot rot unseen."""

import importlib
import pkgutil

import cgeval


def test_every_module_under_cgeval_imports() -> None:
    names = [m.name for m in pkgutil.walk_packages(cgeval.__path__, "cgeval.")]
    assert "cgeval.adapters.profiler" in names
    for name in names:
        _ = importlib.import_module(name)
