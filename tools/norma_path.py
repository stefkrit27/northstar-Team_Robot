"""Find the norma-core clone and put it on sys.path.

Looks in this order: $NORMA_CORE, <repo>/norma-core, then norma-core next to the repo folder.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_norma_core() -> Path | None:
    candidates = [os.environ.get("NORMA_CORE"), ROOT / "norma-core", ROOT.parent / "norma-core"]
    for c in candidates:
        if c and (Path(c) / "target" / "gen_python").is_dir():
            return Path(c)
    return None


def add_norma_core_to_path() -> Path:
    repo = find_norma_core()
    if repo is None:
        sys.exit(
            "norma-core not found. Clone it inside this repo:\n"
            f"  cd {ROOT} && git clone --depth 1 https://github.com/norma-core/norma-core.git\n"
            "or point to an existing clone: export NORMA_CORE=/path/to/norma-core"
        )
    for p in (repo / "software" / "station" / "shared", repo):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    return repo
