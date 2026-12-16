"""
Interatomic potentials behind one interface, `base.Engine`. Add an entry to ENGINES for a new one.
"""

from __future__ import annotations

from numpy.typing import NDArray

from .base import Engine


def _so3lr(Z, pos, vel, box, name, **kw):
    """SO3LR on a CUDA GPU."""
    from .so3lr import Dynamics, So3

    return Dynamics(So3(Z, pos, box, model=name), pos, vel, **kw)


def _spcfw(Z, pos, vel, box, name, **kw):
    """Flexible SPC/Fw water on the CPU. It cannot break bonds."""
    from .base import Verlet
    from .spcfw import SPCFw

    return Verlet(SPCFw(len(Z) // 3, box, device="cpu").energy_forces, Z, pos, vel, box, **kw)


ENGINES = {"so3lr-tauri-m": _so3lr, "so3lr-tauri-l": _so3lr, "spcfw": _spcfw}


def engine(name: str, Z: NDArray, pos: NDArray, vel: NDArray, box: NDArray, **kw) -> Engine:
    """Make a molecular dynamics engine.

    Parameters
    ----------
    name : str
        Key of ENGINES.
    Z, pos, vel, box : NDArray
        Atomic numbers (N,), positions (N, 3) in A, velocities (N, 3) in A/fs, and box lengths (3,)
        in A.
    **kw
        T, the temperature of the bath in K, gamma, its friction in 1/fs, and seed.

    Returns
    -------
    Engine
    """
    return ENGINES[name](Z, pos, vel, box, name, **kw)
