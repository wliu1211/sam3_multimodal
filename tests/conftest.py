import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# backend/ for `from services...` imports, scripts/ for bench_vsr, sam3/ for the SAM 3 fork package.
for p in (ROOT / "backend", ROOT / "scripts", ROOT / "sam3"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
