import subprocess


def test_import_contracts_hold() -> None:
    result = subprocess.run(
        ["uv", "run", "lint-imports"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout
