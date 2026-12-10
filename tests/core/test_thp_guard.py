"""Unit tests for built-in process-level THP compaction-storm guard."""

from __future__ import annotations

import os
import subprocess
import sys


def test_thp_compaction_guard_auto_enabled_and_opt_out():
    import dexengine  # noqa: F401
    from dexengine.core import thp_guard

    assert os.environ.get("NUMPY_MADVISE_HUGEPAGE") == "0"
    assert "THP_MEM_ALLOC_ENABLE" not in os.environ
    if sys.platform.startswith("linux"):
        assert thp_guard.thp_disabled() is True

    env_allow = {k: v for k, v in os.environ.items() if k != "NUMPY_MADVISE_HUGEPAGE"}
    env_allow["DEXENGINE_ALLOW_THP"] = "1"
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "from dexengine.core import thp_guard; import os; "
            "print(thp_guard.disable_thp_compaction(), os.environ.get('NUMPY_MADVISE_HUGEPAGE'))",
        ],
        env=env_allow,
        text=True,
    ).strip()
    assert out == "False None"
