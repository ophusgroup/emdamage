"""Potentials behind one interface (base.Engine). Add one to ENGINES to make it available by name."""


def _so3lr(Z, pos, vel, box, name, **kw):
    from .so3lr import Dynamics, So3
    return Dynamics(So3(Z, pos, box, model=name), pos, vel, **kw)


def _spcfw(Z, pos, vel, box, name, **kw):
    from .base import Verlet
    from .spcfw import SPCFw
    return Verlet(SPCFw(len(Z) // 3, box, device="cpu").energy_forces, Z, pos, vel, box, **kw)


ENGINES = {"so3lr-tauri-m": _so3lr, "so3lr-tauri-l": _so3lr, "spcfw": _spcfw}


def engine(name, Z, pos, vel, box, **kw):
    """kw: T (K), gamma (1/fs), seed."""
    return ENGINES[name](Z, pos, vel, box, name, **kw)
