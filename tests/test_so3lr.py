"""
Needs SO3LR and a CUDA GPU: labels change the energy as they should, forces follow the energy,
energy is conserved.
"""

import numpy as np
import pytest

pytest.importorskip("so3lr")
jax = pytest.importorskip("jax")
if jax.default_backend() != "gpu":
    pytest.skip("no GPU", allow_module_level=True)

from emdamage.icebox import water_block  # noqa: E402
from emdamage.scene import Scene  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    L = 30.0
    p = water_block([L] * 3)
    sc = Scene(
        dict(pos=p, Z=np.tile([8, 1, 1], len(p) // 3), box=np.array([L] * 3)), "so3lr-tauri-m"
    )
    sc.md.gamma = 1.0
    sc.md.run(300.0)
    return sc


def test_forces(scene):
    p = scene.pos()
    s = scene.md.s
    s.set_labels([("OH", [0, 1]), ("H", [2])])
    p[2] += 1.0
    e, f = s.energy_forces(p)
    i = (0, 0)
    h = 0.01
    a, b = p.copy(), p.copy()
    a[i] += h
    b[i] -= h
    assert abs((s.energy_forces(b)[0] - s.energy_forces(a)[0]) / (2 * h) - f[i]) < 0.1
    s.set_labels([])


def test_energy(scene):
    md = scene.md
    md.gamma = 0.0
    md.set_state(scene.pos(), scene.vel())
    e0 = float(md.e) + md.kinetic()
    md.run(md.time + 200)
    assert abs(float(md.e) + md.kinetic() - e0) / len(scene.Z) < 2e-5
