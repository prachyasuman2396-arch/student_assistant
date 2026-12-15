"""Every app module must import on its own, in a fresh interpreter (no import cycles)."""
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULES = sorted(
    ".".join(p.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__")
    for p in (ROOT / "app").rglob("*.py")
)


def _import(module: str):
    proc = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        cwd=ROOT, capture_output=True, text=True, timeout=240,
        env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "LANGSMITH_TRACING": "false",
             "PATH": "/usr/bin:/bin"},
    )
    return module, proc.returncode, proc.stderr.strip().splitlines()[-1:] if proc.returncode else []


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_every_module_imports_standalone():
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_import, MODULES))
    failures = {m: err for m, code, err in results if code != 0}
    assert not failures, failures
