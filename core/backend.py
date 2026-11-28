"""Far-field summation backends.

The heavy part of a pattern calculation is

    N(dir) = sum_p  W_p * exp(j k dir . r_p)

for every direction on the sphere (D directions x P current samples).
`numpy` does it on the CPU in double precision; `mlx` does the same sum on the
Apple GPU (Metal) in single precision using real cos/sin arithmetic.
"""
from __future__ import annotations

import numpy as np

_mx = None
_mlx_error = None


def _load_mlx():
    global _mx, _mlx_error
    if _mx is None and _mlx_error is None:
        try:
            import mlx.core as mx  # type: ignore

            mx.eval(mx.cos(mx.array([0.0])))
            _mx = mx
        except Exception as exc:  # pragma: no cover - depends on the machine
            _mlx_error = str(exc)
    return _mx


def available() -> list[str]:
    names = ["numpy"]
    if _load_mlx() is not None:
        names.append("mlx")
    return names


def default() -> str:
    return "mlx" if _load_mlx() is not None else "numpy"


def resolve(name: str | None) -> str:
    if name in (None, "", "auto"):
        return default()
    if name == "mlx" and _load_mlx() is None:
        return "numpy"
    if name not in ("numpy", "mlx"):
        return default()
    return name


def _sum_numpy(dirs, pts, w, k):
    out = np.empty((dirs.shape[0], w.shape[1]), dtype=np.complex128)
    step = max(256, int(4_000_000 // max(1, pts.shape[0])))
    kp = (k * pts).T.copy()
    for i in range(0, dirs.shape[0], step):
        phase = dirs[i:i + step] @ kp
        out[i:i + step] = np.exp(1j * phase) @ w
    return out


def _sum_mlx(dirs, pts, w, k):
    mx = _mx
    kp = mx.array((k * pts).T.astype(np.float32))
    w_re = mx.array(w.real.astype(np.float32))
    w_im = mx.array(w.imag.astype(np.float32))
    step = max(1024, int(24_000_000 // max(1, pts.shape[0])))
    d32 = dirs.astype(np.float32)
    parts_re, parts_im = [], []
    for i in range(0, dirs.shape[0], step):
        phase = mx.array(d32[i:i + step]) @ kp
        c, s = mx.cos(phase), mx.sin(phase)
        re = c @ w_re - s @ w_im
        im = c @ w_im + s @ w_re
        mx.eval(re, im)
        parts_re.append(np.array(re))
        parts_im.append(np.array(im))
    return np.concatenate(parts_re).astype(np.float64) + 1j * np.concatenate(parts_im)


def radiation_sum(dirs: np.ndarray, pts: np.ndarray, w: np.ndarray, k: float,
                  backend: str = "numpy") -> np.ndarray:
    """Return N (D, C) complex for directions `dirs` (D,3), points `pts` (P,3),
    complex weights `w` (P, C)."""
    if backend == "mlx" and _load_mlx() is not None:
        return _sum_mlx(dirs, pts, w, k)
    return _sum_numpy(dirs, pts, w, k)
