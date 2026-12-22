"""coursekit: helpers supplied by the course. Do not edit this package.

It holds only things that are the same for every student: finding the project
folder, and drawing the standard figures from the standard tables that your
`flysort` functions return (see API_CONTRACT.md). It contains no machine
learning. If a figure looks wrong, the fix belongs in `flysort`, not here.
"""
from __future__ import annotations

import os
from pathlib import Path

from . import plots

__all__ = ["go_to_project_root", "plots"]


def go_to_project_root() -> Path:
    """Make the project folder (the one holding pyproject.toml) the working directory.

    Notebooks live in notebooks/, but every path in this project is written
    relative to the project folder ("data/images", "models/final_model.pt").
    Calling this once at the top of a notebook makes those paths work.
    """
    here = Path.cwd().resolve()
    for folder in (here, *here.parents):
        if (folder / "pyproject.toml").is_file():
            os.chdir(folder)
            return folder
    raise FileNotFoundError("Could not find pyproject.toml above this notebook. Open the notebook from inside the project folder.")
