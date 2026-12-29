"""Cloud/star mutual gravity backends.

Every backend computes the SAME physics — tiered gravitational charge (stars pull
STAR_GRAVITY_MULTIPLIER x their mass), Plummer-style softening — so switching backends changes
speed and numerical error (Barnes-Hut approximation, GPU float32 precision), never the rules.
No backend is bitwise-equivalent to another, and runs are not reproducible across machines:
float addition is not associative, each backend sums forces in a different order, and chaos
amplifies ulp-level differences into divergent histories. That is by design — validate backends
against each other statistically (ensemble behavior), never trajectory-by-trajectory.

Dispatch order (config-gated):
  1. Taichi GPU, all-pairs in float32   — primary; ~0.3 ms per 500-cloud universe
     (~1e-7 relative error vs the float64 CPU paths — all-pairs, but not "exact")
  2. Cython Barnes-Hut quadtree         — approximate long-range, the CPU workhorse
  3. numpy brute-force, all-pairs f64  — reference implementation & last-resort fallback
     ("exact" below means unapproximated — every pair summed, no multipole — not bitwise-stable)
  4. local cell-neighborhood model      — only when BOTH flags are off: the original cheap
     short-range physics (a deliberately different, local-clumping universe)
"""
import numpy as np

from sim.config import *

try:
    from sim import fastphysics as _fastphysics
except Exception:
    _fastphysics = None


def grav_masses(mass, is_star):
    """Tiered gravitational charge: stars pull as a stronger tier than clouds."""
    return mass * np.where(is_star, STAR_GRAVITY_MULTIPLIER, 1.0)


# ── Taichi GPU backend ─────────────────────────────────────────────────────────────────────
_ti_state = {"ready": False, "ok": False, "kernel": None}


def _init_gpu():
    if _ti_state["ready"]:
        return _ti_state["ok"]
    _ti_state["ready"] = True
    try:
        import taichi as ti
        ti.init(arch=ti.gpu)

        @ti.kernel
        def grav_kernel(pos: ti.types.ndarray(dtype=ti.f32, ndim=2),
                        gm: ti.types.ndarray(dtype=ti.f32, ndim=1),
                        force: ti.types.ndarray(dtype=ti.f32, ndim=2),
                        n: ti.i32, G: ti.f32, soft2: ti.f32):
            for i in range(n):
                fx = 0.0
                fy = 0.0
                xi = pos[i, 0]
                yi = pos[i, 1]
                mi = gm[i]
                for j in range(n):
                    if j != i:
                        dx = pos[j, 0] - xi
                        dy = pos[j, 1] - yi
                        d2 = dx * dx + dy * dy + soft2
                        inv = 1.0 / ti.sqrt(d2)
                        f = G * mi * gm[j] / d2
                        fx += dx * inv * f
                        fy += dy * inv * f
                force[i, 0] = fx
                force[i, 1] = fy

        _ti_state["kernel"] = grav_kernel
        _ti_state["ok"] = True
    except Exception as e:
        print("GPU gravity unavailable, falling back to CPU:", e)
        _ti_state["ok"] = False
    return _ti_state["ok"]


def forces_gpu(x, y, gm):
    n = len(x)
    pos = np.empty((n, 2), np.float32)
    pos[:, 0] = x
    pos[:, 1] = y
    force = np.zeros((n, 2), np.float32)
    _ti_state["kernel"](pos, gm.astype(np.float32), force, n,
                        float(MOLECULAR_CLOUD_GRAVITY_CONSTANT), float(BARNES_HUT_SOFTENING ** 2))
    return force[:, 0].astype(np.float64), force[:, 1].astype(np.float64)


# ── numpy brute-force (exact; also the reference the others are tested against) ────────────
def forces_brute(x, y, gm):
    fx, fy = np.empty(len(x)), np.empty(len(x))
    for start in range(0, len(x), 128):
        block = slice(start, start+128)
        dx = x[None, :] - x[block, None]
        dy = y[None, :] - y[block, None]
        d2 = dx * dx + dy * dy + BARNES_HUT_SOFTENING ** 2
        inv = 1.0 / np.sqrt(d2)
        # The i==j term is dx=dy=0 so its directional contribution is exactly zero — no masking needed.
        f = (MOLECULAR_CLOUD_GRAVITY_CONSTANT * gm[block, None] * gm[None, :]) / d2
        fx[block] = np.sum(dx * inv * f, axis=1)
        fy[block] = np.sum(dy * inv * f, axis=1)
    return fx, fy


# ── Cython Barnes-Hut ──────────────────────────────────────────────────────────────────────
def forces_barnes_hut(x, y, gm, *, stats=None):
    n = len(x)
    fx = np.zeros(n)
    fy = np.zeros(n)
    ok = _fastphysics.bh_forces(
        np.ascontiguousarray(x), np.ascontiguousarray(y), np.ascontiguousarray(gm),
        fx, fy, n,
        MOLECULAR_CLOUD_GRAVITY_CONSTANT, BARNES_HUT_SOFTENING ** 2,
        BARNES_HUT_THETA, BARNES_HUT_MAX_DEPTH)
    if not ok:  # tree overflow (pathological input) — fall back to the exact sum
        if stats is not None:
            stats['exact_fallbacks'] += 1
        return forces_brute(x, y, gm)
    return fx, fy


# ── local short-range model (the original spatial-hash physics, cell-mask vectorized) ──────
def forces_local(x, y, gm):
    """Original third-tier physics: each cloud only feels clouds in its 3x3 grid-cell
    neighborhood (cell = SPATIAL_HASH_CELL_SIZE), unsoftened, with a <1px exclusion."""
    cx = np.floor(x / SPATIAL_HASH_CELL_SIZE).astype(np.int64)
    cy = np.floor(y / SPATIAL_HASH_CELL_SIZE).astype(np.int64)
    fx, fy = np.empty(len(x)), np.empty(len(x))
    for start in range(0, len(x), 128):
        block = slice(start, start+128)
        near = (np.abs(cx[None, :] - cx[block, None]) <= 1) & (np.abs(cy[None, :] - cy[block, None]) <= 1)
        dx = x[None, :] - x[block, None]
        dy = y[None, :] - y[block, None]
        d2 = dx * dx + dy * dy
        valid = near & (d2 >= 1.0)
        d2s = np.where(valid, d2, 1.0)
        inv = 1.0 / np.sqrt(d2s)
        f = np.where(valid, (MOLECULAR_CLOUD_GRAVITY_CONSTANT * gm[block, None] * gm[None, :]) / d2s, 0.0)
        fx[block] = np.sum(dx * inv * f, axis=1)
        fy[block] = np.sum(dy * inv * f, axis=1)
    return fx, fy


def cloud_forces(x, y, mass, is_star, *, stats=None):
    """Backend dispatch. Returns (ax, ay) acceleration arrays for v += a*dt.

    Backends sum pairwise F = G*gm_i*gm_j/d^2 (gravitational "charge" gm, tiered by
    STAR_GRAVITY_MULTIPLIER), which is proportional to the receiver's own charge — dividing by
    the receiver's physical mass here converts that into acceleration. Since gm = mass * tier,
    this leaves exactly one surviving factor of `tier`, so a star still free-falls tier-times
    faster than a cloud (the intended charge asymmetry), but acceleration no longer also scales
    with the receiver's raw mass on top of that (which would make heavy clouds/stars runaway-
    accelerate through every close encounter).
    """
    gm = grav_masses(mass, is_star)
    if GPU_GRAVITY_ENABLED and _init_gpu():
        fx, fy = forces_gpu(x, y, gm)
    elif BARNES_HUT_ENABLED:
        if _fastphysics is not None and hasattr(_fastphysics, 'bh_forces'):
            fx, fy = forces_barnes_hut(x, y, gm, stats=stats)
        else:
            fx, fy = forces_brute(x, y, gm)  # same long-range physics, exact
    else:
        fx, fy = forces_local(x, y, gm)
    return fx / mass, fy / mass


def backend_name():
    if GPU_GRAVITY_ENABLED and _ti_state['ok']:
        return 'taichi'
    if not BARNES_HUT_ENABLED:
        return 'local'
    return 'tree' if hasattr(_fastphysics, 'bh_forces') else 'numpy'
