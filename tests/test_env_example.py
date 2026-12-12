"""Guard: every PROOFYX_* variable the code reads must be listed in .env.example."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIRS = ("api", "core", "db")
ENV_NAME = re.compile(r"""["'](PROOFYX_[A-Z0-9_]+)["']""")
# Read as a numbered pool (PROOFYX_API_KEY_1, _2, ...), documented with suffixes.
POOL_PREFIXES = {"PROOFYX_API_KEY"}


def _vars_read_by_code() -> set[str]:
    files = [ROOT / "main.py"]
    for name in SOURCE_DIRS:
        files.extend((ROOT / name).rglob("*.py"))
    found: set[str] = set()
    for path in files:
        found.update(ENV_NAME.findall(path.read_text(encoding="utf-8")))
    return found - POOL_PREFIXES


def test_every_proofyx_variable_is_documented():
    documented = (ROOT / ".env.example").read_text(encoding="utf-8")
    missing = sorted(v for v in _vars_read_by_code() if v not in documented)
    assert not missing, f".env.example is missing: {', '.join(missing)}"


def test_scanner_finds_known_variables():
    # Fails loudly if the regex or source layout changes and the guard goes blind.
    assert {"PROOFYX_MAX_CONCURRENT", "PROOFYX_WEBHOOK_SECRET_KEY"} <= _vars_read_by_code()
