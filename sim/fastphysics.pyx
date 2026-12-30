# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Compiled hot physics loops.

- collide:   cloud-cloud merge detection/resolution (sequential logic with RNG — the one hot
             loop that genuinely can't vectorize). Reads/writes the CloudField arrays in place.
             Enumeration is grid-bucketed: merges are AABB-overlap-gated and cell size is the
             field's max cloud size, so adjacent cells contain every overlapping pair — the
             grid is an exact filter, not an approximation. Falls back to the dense loop when
             the field's extent would make the grid bigger than the pair matrix.
- collide_shocked: the shock-triggered merge pass over a small index list. Upper-triangle on
             purpose — one merge roll per pair per pass, matching the historical Python loop
             (the dense collide rolls each ordered pair, effectively 1-(1-p)^2; routing shocks
             through it would silently raise the shock merge rate).
- bh_forces: Barnes-Hut cloud gravity — flat-array quadtree, nogil. Computes the same force
             formula as the GPU and numpy-brute backends (tiered grav-mass, softening); theta
             controls the approximation. Returns 0 if the node pool overflows (pathological
             input), in which case the caller falls back to the exact numpy sum.
"""

import numpy as np
from cython.parallel cimport prange, threadid
from libc.math cimport sqrt, floor, pow, hypot
from libc.stdlib cimport rand, RAND_MAX


cdef inline bint _try_merge(double[::1] x, double[::1] y, double[::1] size, double[::1] mass,
                            double[::1] vx, double[::1] vy, long[::1] elem,
                            unsigned char[::1] removed, Py_ssize_t i, Py_ssize_t j,
                            double merge_chance, double protostar_threshold, double max_mass,
                            double start_size, double min_size, double start_mass,
                            double growth_rate) noexcept nogil:
    """One candidate pair: compatibility -> AABB overlap -> merge roll -> resolve.
    Returns True when i was consumed (the caller's outer loop must stop scanning i)."""
    cdef Py_ssize_t surv, cons
    cdef bint is_proto, compat
    cdef double merged, s
    is_proto = mass[i] >= protostar_threshold or mass[j] >= protostar_threshold
    compat = is_proto or (elem[i] - elem[j] <= 1 and elem[j] - elem[i] <= 1)
    if not compat:
        return False
    # AABB overlap (same as the historical MolecularCloud.collides_with)
    if not (x[i] < x[j] + size[j] and x[i] + size[i] > x[j]
            and y[i] < y[j] + size[j] and y[i] + size[i] > y[j]):
        return False
    if (<double>rand() / RAND_MAX) >= merge_chance:
        return False
    # Higher element index survives (tie -> i).
    if elem[j] > elem[i]:
        surv = j
        cons = i
    else:
        surv = i
        cons = j
    merged = mass[surv] + mass[cons]
    if merged > 0.0:
        vx[surv] = (mass[surv] * vx[surv] + mass[cons] * vx[cons]) / merged
        vy[surv] = (mass[surv] * vy[surv] + mass[cons] * vy[cons]) / merged
    mass[surv] = merged if merged < max_mass else max_mass
    s = start_size - (mass[surv] - start_mass) * growth_rate
    size[surv] = s if s > min_size else min_size
    removed[cons] = 1
    return cons == i


cpdef void collide(double[::1] x, double[::1] y, double[::1] size, double[::1] mass,
                   double[::1] vx, double[::1] vy, long[::1] elem, unsigned char[::1] removed,
                   Py_ssize_t n, double merge_chance, double protostar_threshold, double max_mass,
                   double start_size, double min_size, double start_mass, double growth_rate):
    """Cloud collision detection + merge. Grid-bucketed candidate enumeration (exact — see
    module docstring); same ordered-pair roll semantics as the historical dense loop, whose
    row-order outer scan is preserved. Only the inner enumeration ORDER differs from the dense
    loop, i.e. the RNG interleaving — statistically identical, bitwise different (by design;
    runs are unrepeatable anyway). Modifies mass/vx/vy/size and `removed` in place."""
    if n < 2:
        return
    cdef Py_ssize_t i, j, k, gi, gj, gx0, gx1, gy0, gy1, c
    cdef double minx, maxx, miny, maxy, smax, cs
    cdef Py_ssize_t gw, gh, ncells
    cdef bint i_dead

    # Field extent and max size set the cell: overlap needs |dx| < max(size_i, size_j) <= smax,
    # so every overlapping partner of i lives within +-1 cell of i's cell.
    minx = x[0]; maxx = x[0]; miny = y[0]; maxy = y[0]; smax = size[0]
    for i in range(1, n):
        if x[i] < minx: minx = x[i]
        if x[i] > maxx: maxx = x[i]
        if y[i] < miny: miny = y[i]
        if y[i] > maxy: maxy = y[i]
        if size[i] > smax: smax = size[i]
    cs = smax if smax > 1.0 else 1.0
    gw = <Py_ssize_t>((maxx - minx) / cs) + 1
    gh = <Py_ssize_t>((maxy - miny) / cs) + 1
    ncells = gw * gh

    if ncells > 4 * n * n or ncells > (1 << 22):
        # Pathological spread: grid would dwarf the pair matrix — dense scan is cheaper.
        with nogil:
            for i in range(n):
                if removed[i]:
                    continue
                for j in range(n):
                    if j == i or removed[j]:
                        continue
                    if _try_merge(x, y, size, mass, vx, vy, elem, removed, i, j,
                                  merge_chance, protostar_threshold, max_mass,
                                  start_size, min_size, start_mass, growth_rate):
                        break
        return

    # Counting sort of bodies into cells (row order preserved within each cell).
    cell_np = np.empty(n, dtype=np.intp)
    start_np = np.zeros(ncells + 1, dtype=np.intp)
    order_np = np.empty(n, dtype=np.intp)
    cdef Py_ssize_t[::1] cell = cell_np
    cdef Py_ssize_t[::1] cstart = start_np
    cdef Py_ssize_t[::1] order = order_np

    with nogil:
        for i in range(n):
            gi = <Py_ssize_t>((x[i] - minx) / cs)
            gj = <Py_ssize_t>((y[i] - miny) / cs)
            cell[i] = gj * gw + gi
            cstart[cell[i] + 1] += 1
        for c in range(ncells):
            cstart[c + 1] += cstart[c]
        for i in range(n):
            order[cstart[cell[i]]] = i
            cstart[cell[i]] += 1
        for c in range(ncells, 0, -1):   # undo the in-place bump: cstart[c] = first index of cell c
            cstart[c] = cstart[c - 1]
        cstart[0] = 0

        for i in range(n):
            if removed[i]:
                continue
            gi = cell[i] % gw
            gj = cell[i] / gw
            gx0 = gi - 1 if gi > 0 else 0
            gx1 = gi + 1 if gi + 1 < gw else gw - 1
            gy0 = gj - 1 if gj > 0 else 0
            gy1 = gj + 1 if gj + 1 < gh else gh - 1
            i_dead = False
            for gj in range(gy0, gy1 + 1):
                for gi in range(gx0, gx1 + 1):
                    c = gj * gw + gi
                    for k in range(cstart[c], cstart[c + 1]):
                        j = order[k]
                        if j == i or removed[j]:
                            continue
                        if _try_merge(x, y, size, mass, vx, vy, elem, removed, i, j,
                                      merge_chance, protostar_threshold, max_mass,
                                      start_size, min_size, start_mass, growth_rate):
                            i_dead = True
                            break
                    if i_dead:
                        break
                if i_dead:
                    break


cpdef void collide_shocked(long[::1] idx, double[::1] x, double[::1] y, double[::1] size,
                           double[::1] mass, double[::1] vx, double[::1] vy, long[::1] elem,
                           unsigned char[::1] removed, Py_ssize_t m, double merge_chance,
                           double protostar_threshold, double max_mass, double start_size,
                           double min_size, double start_mass, double growth_rate) nogil:
    """Shock-triggered merge pass: upper-triangle over the shocked index list `idx` (length m),
    one roll per pair per pass — the exact statistics of the historical Python loop in
    physics._triggered_mergers, which stays as the semantic reference/fallback."""
    cdef Py_ssize_t a, b, i, j
    for a in range(m):
        i = idx[a]
        if removed[i]:
            continue
        for b in range(a + 1, m):
            j = idx[b]
            if removed[j]:
                continue
            if _try_merge(x, y, size, mass, vx, vy, elem, removed, i, j,
                          merge_chance, protostar_threshold, max_mass,
                          start_size, min_size, start_mass, growth_rate):
                break


cpdef bint bh_forces(double[::1] x, double[::1] y, double[::1] gm,
                     double[::1] fx, double[::1] fy, Py_ssize_t n,
                     double G, double soft2, double theta, int max_depth):
    """Barnes-Hut mutual gravity over the whole field. Flat-array quadtree: nodes are rows in
    preallocated arrays, leaf bodies are linked lists. Same physics as forces_brute; theta is
    the opening angle (0 = exact)."""
    if n < 2:
        return True

    cdef Py_ssize_t cap_nodes = 8 * n + 4 * max_depth + 64
    cdef int[::1] child = np.full(cap_nodes * 4, -1, dtype=np.int32)
    cdef double[::1] ncx = np.zeros(cap_nodes)
    cdef double[::1] ncy = np.zeros(cap_nodes)
    cdef double[::1] nm = np.zeros(cap_nodes)
    cdef double[::1] nx0 = np.zeros(cap_nodes)
    cdef double[::1] ny0 = np.zeros(cap_nodes)
    cdef double[::1] nsz = np.zeros(cap_nodes)
    cdef int[::1] ndepth = np.zeros(cap_nodes, dtype=np.int32)
    cdef signed char[::1] internal = np.zeros(cap_nodes, dtype=np.int8)
    cdef int[::1] first_body = np.full(cap_nodes, -1, dtype=np.int32)
    cdef int[::1] next_body = np.full(n, -1, dtype=np.int32)
    cdef int[::1] job_body = np.zeros(n + 8, dtype=np.int32)
    cdef int[::1] job_node = np.zeros(n + 8, dtype=np.int32)
    cdef int[::1] job_com = np.zeros(n + 8, dtype=np.int32)
    # At most three pending siblings per level, plus the current node.
    cdef int workers = 4 if n >= 2048 else 1
    cdef Py_ssize_t stride = 3 * min(max(0, max_depth), cap_nodes) + 4
    cdef int[::1] stacks = np.empty(workers * stride, dtype=np.int32)
    cdef int* tstack

    cdef Py_ssize_t i
    cdef int node_count, node, b, ob, q, ch, sp, jsp, do_com
    cdef double minx, maxx, miny, maxy, size0, half, total
    cdef double xi, yi, mi, dx, dy, d2, dist_sq, inv, f, accx, accy
    cdef double theta2 = theta * theta
    cdef bint ok = True

    with nogil:
        # ── bounding square ──
        minx = x[0]; maxx = x[0]; miny = y[0]; maxy = y[0]
        for i in range(1, n):
            if x[i] < minx: minx = x[i]
            if x[i] > maxx: maxx = x[i]
            if y[i] < miny: miny = y[i]
            if y[i] > maxy: maxy = y[i]
        size0 = maxx - minx
        if maxy - miny > size0:
            size0 = maxy - miny
        if size0 < 1.0:
            size0 = 1.0
        size0 = size0 * 1.0001 + 1.0

        # ── build ──
        node_count = 1
        nx0[0] = minx; ny0[0] = miny; nsz[0] = size0; ndepth[0] = 0

        for i in range(n):
            jsp = 0
            job_body[jsp] = <int>i
            job_node[jsp] = 0
            # a job folds COM at its start node unless it's a re-insertion after subdivision
            # (the node's COM already counts that body) — the flag travels with the job
            job_com[jsp] = 1
            jsp += 1
            while jsp > 0:
                jsp -= 1
                b = job_body[jsp]
                node = job_node[jsp]
                do_com = job_com[jsp]
                while True:
                    if do_com:
                        if nm[node] == 0.0:
                            ncx[node] = x[b]
                            ncy[node] = y[b]
                        else:
                            total = nm[node] + gm[b]
                            ncx[node] = (ncx[node] * nm[node] + x[b] * gm[b]) / total
                            ncy[node] = (ncy[node] * nm[node] + y[b] * gm[b]) / total
                        nm[node] += gm[b]
                    do_com = 1
                    if internal[node] == 0:
                        if first_body[node] == -1:
                            first_body[node] = b
                            next_body[b] = -1
                            break
                        if ndepth[node] >= max_depth:
                            next_body[b] = first_body[node]
                            first_body[node] = b
                            break
                        # subdivide: re-queue resident bodies (COM here already counts them)
                        internal[node] = 1
                        ob = first_body[node]
                        first_body[node] = -1
                        while ob != -1:
                            job_body[jsp] = ob
                            job_node[jsp] = node
                            job_com[jsp] = 0
                            jsp += 1
                            ob = next_body[ob]
                        # fall through: place b into a child (COM at this node already folded)
                    # descend
                    half = nsz[node] * 0.5
                    q = 0
                    dx = nx0[node]
                    dy = ny0[node]
                    if x[b] >= nx0[node] + half:
                        q += 1
                        dx = nx0[node] + half
                    if y[b] >= ny0[node] + half:
                        q += 2
                        dy = ny0[node] + half
                    ch = child[node * 4 + q]
                    if ch == -1:
                        if node_count >= cap_nodes:
                            ok = False
                            break
                        ch = node_count
                        node_count += 1
                        nx0[ch] = dx
                        ny0[ch] = dy
                        nsz[ch] = half
                        ndepth[ch] = ndepth[node] + 1
                        child[node * 4 + q] = ch
                    node = ch
                if not ok:
                    break
            if not ok:
                break

        # ── traverse ──
        if ok:
            # Each receiver visits the same nodes in the same order.
            for i in prange(n, num_threads=workers, use_threads_if=workers > 1, schedule='static'):
                tstack = &stacks[threadid() * stride]
                xi = x[i]
                yi = y[i]
                mi = gm[i]
                accx = 0.0
                accy = 0.0
                sp = 0
                tstack[sp] = 0
                sp = sp + 1
                while sp > 0:
                    sp = sp - 1
                    node = tstack[sp]
                    if internal[node] == 0:
                        b = first_body[node]
                        while b != -1:
                            if b != <int>i:
                                dx = x[b] - xi
                                dy = y[b] - yi
                                d2 = dx * dx + dy * dy + soft2
                                inv = 1.0 / sqrt(d2)
                                f = G * mi * gm[b] / d2
                                accx = accx + dx * inv * f
                                accy = accy + dy * inv * f
                            b = next_body[b]
                        continue
                    dx = ncx[node] - xi
                    dy = ncy[node] - yi
                    dist_sq = dx * dx + dy * dy
                    # Opening criterion: treat the node as a single mass when size/dist < theta.
                    if nsz[node] * nsz[node] < theta2 * dist_sq:
                        d2 = dist_sq + soft2
                        inv = 1.0 / sqrt(d2)
                        f = G * mi * nm[node] / d2
                        accx = accx + dx * inv * f
                        accy = accy + dy * inv * f
                    else:
                        for q in range(4):
                            ch = child[node * 4 + q]
                            if ch != -1:
                                tstack[sp] = ch
                                sp = sp + 1
                fx[i] = accx
                fy[i] = accy

    return ok

cpdef tuple local_compact_gravity(double[::1] x, double[::1] y,
                                  double[::1] vx, double[::1] vy,
                                  double[::1] mass, Py_ssize_t n,
                                  double body_x, double body_y,
                                  double body_mass, double gravity,
                                  double delta_time, double cell_size):
    """Apply one compact object's local cloud pull and return its recoil."""
    cdef Py_ssize_t i
    cdef long bx = <long>floor(body_x / cell_size)
    cdef long by = <long>floor(body_y / cell_size)
    cdef long cx, cy
    cdef double dx, dy, d2, dist, kick_x, kick_y
    cdef double recoil_x = 0., recoil_y = 0.
    with nogil:
        for i in range(n):
            cx = <long>floor(x[i] / cell_size)
            cy = <long>floor(y[i] / cell_size)
            if cx < bx - 1 or cx > bx + 1 or cy < by - 1 or cy > by + 1:
                continue
            dx = x[i] - body_x
            dy = y[i] - body_y
            d2 = dx * dx + dy * dy
            if d2 < 1.:
                continue
            dist = sqrt(d2)
            kick_x = dx / dist * gravity * body_mass / d2 * delta_time
            kick_y = dy / dist * gravity * body_mass / d2 * delta_time
            vx[i] -= kick_x
            vy[i] -= kick_y
            recoil_x += kick_x * mass[i] / body_mass
            recoil_y += kick_y * mass[i] / body_mass
    return recoil_x, recoil_y


def compact_pairs(list bodies, Py_ssize_t first_dwarf, double gravity, double dt,
                  double kilonova_distance, double ia_distance):
    """Kick every pair and record the first available collision per body, in list order."""
    cdef Py_ssize_t n = len(bodies)
    cdef Py_ssize_t i, j
    cdef double[:, ::1] state = np.empty((n, 5))
    cdef unsigned char[::1] matched = np.zeros(n, dtype=np.uint8)
    cdef double dx, dy, distance, d, impulse, ix, iy
    cdef list dwarfs = [], neutron_stars = []
    for i in range(n):
        b = bodies[i]
        state[i, 0] = b.x
        state[i, 1] = b.y
        state[i, 2] = b.vx
        state[i, 3] = b.vy
        state[i, 4] = b.mass
    for i in range(n):
        for j in range(i + 1, n):
            dx = state[j, 0] - state[i, 0]
            dy = state[j, 1] - state[i, 1]
            distance = hypot(dx, dy)
            d = max(1., distance)
            impulse = gravity * (state[i, 4] * state[j, 4]) / (d * d) * dt
            ix = dx / d * impulse
            iy = dy / d * impulse
            state[i, 2] += ix / state[i, 4]
            state[i, 3] += iy / state[i, 4]
            state[j, 2] -= ix / state[j, 4]
            state[j, 3] -= iy / state[j, 4]

            # Matching never skips a gravitational interaction. All kicks precede events.
            if matched[i] or matched[j]:
                continue
            if i >= first_dwarf and distance < ia_distance:
                dwarfs.append((bodies[i], bodies[j]))
            elif j < first_dwarf and distance < kilonova_distance:
                neutron_stars.append((bodies[i], bodies[j]))
            else:
                continue
            matched[i] = matched[j] = 1
    for i in range(n):
        b = bodies[i]
        b.vx = state[i, 2]
        b.vy = state[i, 3]
    return dwarfs, neutron_stars


def kernel_threads():
    """Observe the runtime team size for the four-thread physics regions."""
    cdef int[::1] workers = np.zeros(4, dtype=np.intc)
    cdef int i
    for i in prange(4, nogil=True, num_threads=4, schedule='static'):
        workers[i] = threadid()
    return max(workers) + 1


cdef struct DiskKick:
    double ux, uy, magnitude, target, falloff


cdef inline DiskKick _disk_kick(double dx, double dy, double gm, double soft2,
                                double dt, double radius, double direction,
                                double exponent) noexcept nogil:
    cdef double dist = max(1., sqrt(dx*dx + dy*dy))
    cdef double soft = sqrt(dist*dist + soft2)
    cdef double accel = gm / (soft*soft)
    cdef DiskKick result
    result.ux = dx / soft
    result.uy = dy / soft
    result.magnitude = accel * dt
    result.target = 0.
    result.falloff = -1.
    if dist < radius:
        result.target = direction * sqrt(accel*dist)
        result.falloff = pow(1. - dist/radius, exponent)
    return result


cpdef tuple black_hole_cloud_kicks(double[::1] x, double[::1] y,
                                   double[::1] vx, double[::1] vy,
                                   double[::1] cloud_mass,
                                   unsigned char[::1] alive, Py_ssize_t n,
                                   double hole_x, double hole_y,
                                   double hole_vx, double hole_vy,
                                   double hole_mass, double delta_time,
                                   double swirl_radius, double angular_momentum,
                                   double gravity, double softening,
                                   double swirl_exponent, double swirl_rate,
                                   double circularization):
    """Apply uncaptured cloud gravity and disk kicks, returning hole recoil."""
    cdef Py_ssize_t i
    cdef double ux, uy, kick
    cdef double rec_x = 0., rec_y = 0., frame_vx, frame_vy
    cdef double tx, ty, cur_t, target_t, falloff, blend, dvt, cur_r, circ, dvr
    cdef double swirl_dir = 1. if angular_momentum >= 0. else -1.
    cdef double gm = gravity * hole_mass, soft2 = softening * softening
    cdef DiskKick field
    cdef DiskKick* fields = NULL
    cdef unsigned char[::1] scratch
    # Precompute only position-dependent terms. Recoil, the moving frame
    # and every update of live velocities must stay in cloud row order.
    if n >= 4096:
        scratch = np.empty((n, sizeof(DiskKick)), dtype=np.uint8).ravel()
        fields = <DiskKick*>&scratch[0]
        for i in prange(n, nogil=True, num_threads=4, schedule='static'):
            if alive[i]:
                fields[i] = _disk_kick(hole_x-x[i], hole_y-y[i], gm, soft2, delta_time,
                                       swirl_radius, swirl_dir, swirl_exponent)
    with nogil:
        for i in range(n):
            if not alive[i]:
                continue
            if fields != NULL:
                field = fields[i]
            else:
                field = _disk_kick(hole_x-x[i], hole_y-y[i], gm, soft2, delta_time,
                                   swirl_radius, swirl_dir, swirl_exponent)
            ux, uy, kick = field.ux, field.uy, field.magnitude
            falloff, target_t = field.falloff, field.target
            frame_vx = hole_vx - rec_x
            frame_vy = hole_vy - rec_y
            vx[i] += ux * kick
            vy[i] += uy * kick
            if falloff >= 0.:
                tx = -uy
                ty = ux
                cur_t = (vx[i] - frame_vx) * tx + (vy[i] - frame_vy) * ty
                blend = swirl_rate * falloff * delta_time
                if blend > 1.:
                    blend = 1.
                dvt = (target_t - cur_t) * blend
                vx[i] += dvt * tx
                vy[i] += dvt * ty
                cur_r = (vx[i] - frame_vx) * ux + (vy[i] - frame_vy) * uy
                circ = circularization * falloff * delta_time
                if circ > 1.:
                    circ = 1.
                dvr = -cur_r * circ
                vx[i] += dvr * ux
                vy[i] += dvr * uy
            rec_x += ux * kick * cloud_mass[i] / hole_mass
            rec_y += uy * kick * cloud_mass[i] / hole_mass
    return rec_x, rec_y


cpdef void black_hole_captures(double[::1] x, double[::1] y,
                               double[::1] vx, double[::1] vy,
                               unsigned char[::1] alive,
                               unsigned char[::1] captured,
                               Py_ssize_t n, double hole_x, double hole_y,
                               double hole_vx, double hole_vy,
                               double delta_time, double capture_radius):
    """Mark swept cloud paths that cross the hole's event horizon."""
    cdef Py_ssize_t i
    cdef double dx, dy, mx, my, move2, t, cx, cy
    cdef double radius2 = capture_radius * capture_radius
    with nogil:
        for i in range(n):
            captured[i] = 0
            if not alive[i]:
                continue
            dx = hole_x - x[i]
            dy = hole_y - y[i]
            mx = (vx[i] - hole_vx) * delta_time
            my = (vy[i] - hole_vy) * delta_time
            # Reject paths entirely outside the capture square before
            # projecting onto the segment. Keep exact tangencies for the test.
            if abs(dx) - abs(mx) > capture_radius or abs(dy) - abs(my) > capture_radius:
                continue
            move2 = mx * mx + my * my
            if move2 > 0.:
                t = (dx * mx + dy * my) / move2
                if t < 0.:
                    t = 0.
                elif t > 1.:
                    t = 1.
            else:
                t = 0.
            cx = dx - t * mx
            cy = dy - t * my
            if cx * cx + cy * cy < radius2:
                captured[i] = 1


cdef struct WaveHit:
    Py_ssize_t row
    double dvx, dvy


# Bounds cover consecutive canonical rows, so walking intersecting leaves
# never changes which hit exhausts the budget. Only positions matter here.
DEF WAVE_BLOCK = 128

cdef inline bint _outside(double* box, double x, double y, double inner2,
                          double outer2) noexcept nogil:
    cdef double dx = max(0., box[0]-x, x-box[1])
    cdef double dy = max(0., box[2]-y, y-box[3])
    if dx*dx + dy*dy > outer2:
        return True
    dx = max(abs(box[0]-x), abs(box[1]-x))
    dy = max(abs(box[2]-y), abs(box[3]-y))
    return dx*dx + dy*dy < inner2


cdef double _wave(double[::1] x, double[::1] y, double[::1] vx, double[::1] vy,
                  double[::1] shock, double origin_x, double origin_y, double radius,
                  double width, double strength, double exponent, double delta_time,
                  double shock_duration, double budget, WaveHit* hits, Py_ssize_t* count,
                  double* boxes) noexcept nogil:
    """Push clouds in the wave band. A merger spends its energy in cloud row order."""
    cdef Py_ssize_t i
    cdef double inner = max(0., radius - width)
    cdef double outer = radius + width
    cdef double dx, dy, d2, distance, ripple, kick, spent = 0.
    cdef Py_ssize_t start
    if budget <= 0.:
        return budget
    for start in range(0, x.shape[0], WAVE_BLOCK):
        if boxes != NULL and _outside(boxes+4*(start//WAVE_BLOCK), origin_x, origin_y,
                                      inner*inner, outer*outer):
            continue
        for i in range(start, min(start+WAVE_BLOCK, x.shape[0])):
            dx = x[i] - origin_x
            dy = y[i] - origin_y
            d2 = dx * dx + dy * dy
            if d2 > outer * outer or d2 < inner * inner or d2 == 0.:
                continue
            distance = sqrt(d2)
            ripple = abs(distance - radius)
            if ripple >= width:
                continue
            kick = strength * (1. - ripple / width) / pow(ripple + 1., exponent) * delta_time
            if hits == NULL:
                vx[i] += dx / distance * kick
                vy[i] += dy / distance * kick
                shock[i] = shock_duration
            else:
                hits[count[0]].row = i
                hits[count[0]].dvx = dx / distance * kick
                hits[count[0]].dvy = dy / distance * kick
                count[0] += 1
            # The last cloud receives the full kick even if that exhausts the budget.
            spent += kick * 0.01
            if spent >= budget:
                return budget - spent
    return budget - spent


cpdef double pulse_cloud_kicks(double[::1] x, double[::1] y, double[::1] vx,
                               double[::1] vy, double[::1] shock,
                               double origin_x, double origin_y, double radius,
                               double width, double strength, double exponent,
                               double delta_time, double shock_duration, double budget):
    with nogil:
        return _wave(x, y, vx, vy, shock, origin_x, origin_y, radius, width,
                     strength, exponent, delta_time, shock_duration, budget, NULL, NULL, NULL)


def merger_cloud_batch(double[::1] x, double[::1] y, double[::1] vx, double[::1] vy,
                       double[::1] shock, double[:, ::1] waves, double width,
                       double delta_time, double shock_duration):
    """Each wave reads only positions. Record kicks privately, then apply in
    wave order so overlapping fronts give exactly the same velocity sums."""
    cdef Py_ssize_t n = x.shape[0], m = waves.shape[0]
    cdef Py_ssize_t start, j, i, end, row
    cdef Py_ssize_t counts[8]
    cdef double[::1] budgets = np.empty(m)
    cdef WaveHit* hit
    if waves.shape[1] != 5 or min(y.shape[0], vx.shape[0], vy.shape[0], shock.shape[0]) < n:
        raise ValueError("Invalid wave or cloud arrays")
    # Eight fronts at a time bounds scratch space independently of pulse count.
    cdef unsigned char[::1] scratch = np.empty((8 * max(1, n), sizeof(WaveHit)), dtype=np.uint8).ravel()
    cdef WaveHit* hits = <WaveHit*>&scratch[0]
    # Geometry is immutable for this call. Discard all bounds on return,
    # before any capture, streaming, drift or row reordering can occur.
    cdef Py_ssize_t blocks = (n + WAVE_BLOCK-1)//WAVE_BLOCK
    cdef double[::1] boxes = np.empty(max(1, 4*blocks))
    cdef double* box
    with nogil:
        for j in range(blocks):
            start = j*WAVE_BLOCK
            box = &boxes[j*4]
            box[0] = box[1] = x[start]
            box[2] = box[3] = y[start]
            for i in range(start+1, min(n, start+WAVE_BLOCK)):
                box[0] = min(box[0], x[i])
                box[1] = max(box[1], x[i])
                box[2] = min(box[2], y[i])
                box[3] = max(box[3], y[i])
        start = 0
        while start < m:
            end = min(start + 8, m)
            for j in prange(start, end, num_threads=4, schedule='dynamic'):
                counts[j-start] = 0
                budgets[j] = _wave(x, y, vx, vy, shock, waves[j,0], waves[j,1], waves[j,2],
                                   width, waves[j,3], 1.5, delta_time, shock_duration,
                                   waves[j,4], hits + (j-start)*n, &counts[j-start], &boxes[0])
            for j in range(end-start):
                for i in range(counts[j]):
                    hit = &hits[j*n + i]
                    row = hit.row
                    vx[row] += hit.dvx
                    vy[row] += hit.dvy
                    shock[row] = shock_duration
            start = end
    return np.asarray(budgets)


cpdef bint merger_wall(double[::1] radii, double[::1] cos_a, double[::1] sin_a,
                       double[::1] velocity, double[::1] flash, unsigned char[::1] crossed,
                       double offset_x, double offset_y, double radius, double width,
                       double impulse, double limit, double expansion, double ripple):
    """Strike each moving vertex once, stopping the wave after the last crossing."""
    cdef Py_ssize_t i
    cdef double dx, dy, distance, kick, uniform, total = 0.
    cdef bint finished = True
    with nogil:
        for i in range(radii.shape[0]):
            if crossed[i]:
                continue
            dx = offset_x + radii[i] * cos_a[i]
            dy = offset_y + radii[i] * sin_a[i]
            distance = sqrt(dx * dx + dy * dy)
            if distance > radius + 1e-9:
                finished = False
                continue
            crossed[i] = 1
            flash[i] = max(flash[i], 0.9)
            kick = min(impulse * width / (width + distance), limit)
            velocity[i] += ripple * kick
            total += kick
        if expansion != ripple and total != 0.:
            uniform = (expansion - ripple) * (total / radii.shape[0])
            for i in range(radii.shape[0]):
                velocity[i] += uniform
    return finished


def nearby_trials(const Py_ssize_t[::1] trials, const double[::1] x, const double[::1] y,
                  Py_ssize_t n, double reach, const Py_ssize_t[::1] shocked=None):
    """Filter sampled pair indices in canonical order, before any clock draws.

    Positions stay fixed throughout a merge pass. The caller supplies a bound
    on all current and possible post-merge sizes, never a stale survivor size.
    """
    cdef Py_ssize_t[::1] src = np.empty(trials.shape[0], dtype=np.intp)
    cdef Py_ssize_t[::1] dst = np.empty(trials.shape[0], dtype=np.intp)
    cdef Py_ssize_t k, h, a, b, i, j, m = 2*n-1, used = 0
    cdef bint triangular = shocked is not None
    cdef Py_ssize_t limit = n*(n-1)//2 if triangular else n*n
    if n < 1 or x.shape[0] != y.shape[0] or (triangular and shocked.shape[0] != n):
        raise ValueError("Invalid trial domain")
    with nogil:
        for k in range(trials.shape[0]):
            h = trials[k]
            if h < 0 or h >= limit:
                raise ValueError("Invalid pair")
            if triangular:
                a = <Py_ssize_t>((m - sqrt(m*m - 8*h)) * .5)
                b = h - a*(m-a)//2 + a+1
                if a < 0 or a >= n or b < 0 or b >= n:
                    raise ValueError("Invalid triangular index")
                i, j = shocked[a], shocked[b]
            else:
                i, j = h//n, h%n
            if i < 0 or j < 0 or i >= x.shape[0] or j >= x.shape[0]:
                raise ValueError("Invalid cloud index")
            if abs(x[i]-x[j]) <= reach and abs(y[i]-y[j]) <= reach:
                src[used], dst[used] = i, j
                used += 1
    return np.asarray(src[:used]), np.asarray(dst[:used])
