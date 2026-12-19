"""The captured step's maths must never read a tensor back to the host.

A ``.item()``, ``.cpu()``, ``.tolist()`` or ``float(tensor)`` inside the step syncs the stream and,
under CUDA-graph capture, freezes the value seen at capture time into every replay.
"""

import ast
from pathlib import Path

import pytest

_CORE = Path(__file__).parents[2] / "src" / "cgeval" / "core"
_STEP_MODULES = ("fastmath.py", "metrics.py", "phase_fsm.py")
_SYNC_METHODS = frozenset({"item", "cpu", "tolist", "numpy"})
_SYNC_BUILTINS = frozenset({"float", "int", "bool"})


def _host_syncs(source: str) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in _SYNC_METHODS:
            found.append(f"line {node.lineno}: .{func.attr}()")
        is_builtin = isinstance(func, ast.Name) and func.id in _SYNC_BUILTINS
        if is_builtin and node.args and not isinstance(node.args[0], ast.Constant):
            found.append(f"line {node.lineno}: {ast.unparse(node)}")
    return found


@pytest.mark.parametrize("module", _STEP_MODULES)
def test_step_maths_has_no_host_sync(module: str) -> None:
    assert _host_syncs((_CORE / module).read_text(encoding="utf-8")) == []


def test_the_rule_catches_a_bias_correction_read() -> None:
    planted = "bc1 = (1.0 - beta1**step).item()\nscale = float(step)\n"
    assert len(_host_syncs(planted)) == 2
