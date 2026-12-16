"""Charge and spin of clusters of atoms for the standard SO3LR calculator.

`so3lr` does the same for the fast engine. This version works with the ASE calculator and serves to
fit corrections. Each atom belongs to a segment with its own charge and number of unpaired
electrons. Segments should look like the training structures: an ion or radical with the few
molecules around it. Segment 0 is the rest of the box, which is neutral with closed shells.

Call `patch` once, then `set_labels` before making a calculator, since labels are compiled in.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

LABEL: dict = dict(seg=None, Q=None, S=None)


def set_labels(
    seg: NDArray | None = None, Q: NDArray | None = None, S: NDArray | None = None
) -> None:
    """Set the labels for the next calculator.

    Parameters
    ----------
    seg : array_like, optional
        Segment of each atom, (N,).
    Q, S : array_like, optional
        Charge and number of unpaired electrons of each segment.
    """
    LABEL.update(
        seg=None if seg is None else np.asarray(seg, np.int32),
        Q=None if Q is None else np.asarray(Q, float),
        S=None if S is None else np.asarray(S, float),
    )


def patch() -> None:
    """Replace the charge and spin embedding of SO3LR by one that works per segment."""
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    from so3lr.mlff.nn.embed import embed_sparse as E
    from so3lr.mlff.nn.observable import observable_sparse as O

    if getattr(E, "_emdamage", False):
        return
    Residual = E.Residual

    class ChargeSpinEmbedSparse(nn.Module):  # same name and parameters as the original
        num_features: int
        activation_fn: str = "silu"
        zmax: int = 118

        @nn.compact
        def __call__(self, atomic_numbers, psi, batch_segments, graph_mask, *args, **kwargs):
            seg, nseg = batch_segments, len(graph_mask)
            if LABEL["seg"] is not None:
                which = "Q" if type(self.parent).__name__ == "ChargeEmbedSparse" else "S"
                seg, psi = jnp.asarray(LABEL["seg"]), jnp.asarray(LABEL[which], psi.dtype)
                nseg = len(LABEL[which])
            q = nn.Embed(num_embeddings=self.zmax + 1, features=self.num_features)(atomic_numbers)
            neg = (psi // jnp.inf).astype(jnp.int32)
            k = nn.Embed(num_embeddings=2, features=self.num_features)(neg)[seg]
            v = nn.Embed(num_embeddings=2, features=self.num_features)(neg)[seg]
            y = nn.softplus((q * k).sum(-1) / jnp.sqrt(self.num_features))
            den = jax.ops.segment_sum(y, segment_ids=seg, num_segments=nseg)
            a = psi[seg] * y / jnp.where(den > 0, den, 1.0)[seg]
            return Residual(use_bias=False, activation_fn=getattr(jax.nn, self.activation_fn))(
                a[:, None] * v
            )

    E.ChargeSpinEmbedSparse = ChargeSpinEmbedSparse
    orig = O.PartialChargesSparse.__call__

    def charges(self, inputs, *args, **kwargs):
        if LABEL["seg"] is not None:
            inputs = dict(
                inputs,
                residue_charge=jnp.asarray(LABEL["Q"])[None],
                residue_segments=jnp.asarray(LABEL["seg"]),
            )
        return orig(self, inputs, *args, **kwargs)

    O.PartialChargesSparse.__call__ = charges
    E._emdamage = True


def cluster(pos: NDArray, centers: NDArray, n_mol: int, box: NDArray | None = None) -> NDArray:
    """Atoms of the `n_mol` molecules (ordered O, H, H) nearest to any of the center points."""
    O = pos[::3]
    d = np.full(len(O), np.inf)
    for c in np.atleast_2d(centers):
        v = O - c
        if box is not None:
            v = v - box * np.round(v / box)
        d = np.minimum(d, np.linalg.norm(v, axis=1))
    m = np.argsort(d)[:n_mol]
    return np.sort(np.concatenate([3 * m, 3 * m + 1, 3 * m + 2]))
