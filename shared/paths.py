"""Path helper used by the study scripts.

During the study, resolve() mapped absolute paths of earlier servers to their location on the authors' cluster. In this
release it returns every path unchanged; relative paths are read from the root of the repository. Placeholders such as
<COHORT_DATA>, <WEIGHTS>, <ENVS> and <REGISTRY> mark local resources that a user sets up (see docs/README.md).
This module only maps paths; it never reads data.
"""
from __future__ import annotations

import os
from pathlib import Path

ADAGENT_ROOT = Path(os.environ.get("ADAGENT_ROOT", str(Path(__file__).resolve().parents[1])))


def resolve(old: str | os.PathLike) -> Path:
    return Path(old)


def resolve_str(old) -> str:
    return str(resolve(old))
