"""DexEngine package entry: apply process-level THP compaction-storm guard before NumPy imports."""

from __future__ import annotations

from dexengine.core.thp_guard import disable_thp_compaction

disable_thp_compaction()
