"""Finding SUMO and starting a simulation through libsumo (fast) or TraCI (for the GUI)."""

from __future__ import annotations

import itertools
import os
import shutil
import weakref
from pathlib import Path
from types import ModuleType
from typing import Any


def sumo_home() -> Path:
    """SUMO's install folder: $SUMO_HOME if set, otherwise the eclipse-sumo package."""
    if env := os.environ.get("SUMO_HOME"):
        return Path(env)
    try:
        import sumo  # the eclipse-sumo wheel

        return Path(sumo.SUMO_HOME)
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise RuntimeError(
            "SUMO not found. Install the project dependencies (uv sync) or set SUMO_HOME."
        ) from exc


def sumo_binary(name: str = "sumo") -> str:
    """Path to a SUMO tool such as ``sumo``, ``sumo-gui`` or ``netconvert``."""
    candidate = sumo_home() / "bin" / name
    for path in (candidate, candidate.with_suffix(".exe")):
        if path.is_file():
            return str(path)
    found = shutil.which(name)
    if found:
        return found
    raise RuntimeError(f"Could not find the SUMO program {name!r} under {sumo_home()}")


LIBSUMO_TAKEN = (
    "This environment's simulation was closed because another environment started one in "
    "the same process. libsumo runs one simulation per process: create the environments "
    "with use_libsumo=False (TraCI, slower) or run them in separate processes, for example "
    "with gymnasium.vector.AsyncVectorEnv."
)

_libsumo_owner: weakref.ref | None = None
_traci_labels = itertools.count()


def backend(gui: bool = False) -> ModuleType:
    """libsumo runs in-process and is several times faster; the GUI needs TraCI."""
    os.environ.setdefault("SUMO_HOME", str(sumo_home()))
    if gui:
        import traci

        return traci
    import libsumo

    return libsumo


def start(args: list[str], *, gui: bool = False, use_libsumo: bool = True, owner: Any = None):
    """Start SUMO with ``args`` and return the connection to drive it.

    libsumo (the default) runs SUMO inside this process, several times faster than TraCI,
    but only one simulation at a time. When another ``owner`` still holds it, that owner's
    simulation is closed first and its ``sumo_taken_over`` flag is set, so its next step
    fails with a clear message rather than driving the wrong simulation. With
    ``use_libsumo=False`` (or the GUI) each call gets its own TraCI connection, so any
    number of simulations can run side by side.

    An owner is an object with a ``_sumo`` connection attribute and a ``close_sim()``
    method, such as the environments.
    """
    global _libsumo_owner
    os.environ.setdefault("SUMO_HOME", str(sumo_home()))
    if gui or not use_libsumo:
        import traci

        label = f"junctioniq-{os.getpid()}-{next(_traci_labels)}"
        traci.start(args, label=label)
        return traci.getConnection(label)

    import libsumo

    previous = _libsumo_owner() if _libsumo_owner is not None else None
    if previous is not None and previous is not owner and previous._sumo is not None:
        previous.close_sim()
        previous.sumo_taken_over = True
    libsumo.start(args)
    _libsumo_owner = weakref.ref(owner) if owner is not None else None
    return libsumo
