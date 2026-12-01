#!/usr/bin/env python3
"""
Offset sweep for the overlap of consecutive Spectre levels (OVERLAP.md, section 4).

The older level P_k is moved by a rigid motion m (rotation about the origin, then a
shift) before it is laid on P_(k+1).  Child 0 of P_(k+1) is R(P_k), R: x -> -x, so the
only isometry that exchanges m(P_k) and R(P_k) is

    g = R o m^-1        (orientation reversing: a reflection or a glide reflection)

and the paired part S = m(P_k) n R(P_k) is mirror-symmetric exactly when g is a pure
reflection, i.e. when its glide length is 0.  For a pure shift m = (dx, dy):
axis x = dx/2, glide = |dy|.  For a pure rotation by a: axis through the origin at
90 - a/2 degrees, glide 0.

    python3 spectre_overlap_offset.py            # sweep + figure + json (about 2 min)
    python3 spectre_overlap_offset.py --check    # assertions only

Needs numpy, matplotlib, shapely.
"""
import sys, os, json, math, argparse
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path: sys.path.insert(0, _here)
import spectre_overlap as so

R = np.array([[-1.0, 0.0], [0.0, 1.0]])


def exchange_map(motion):
    """g = R o m^-1 as (A, t): g(y) = A y + t; plus (axis angle mod 180, glide length, point on the axis)"""
    ang, dx, dy = motion
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    Q = np.array([[c, -s], [s, c]])
    A = R @ Q.T
    t = -A @ np.array([dx, dy])
    half = 0.5 * math.atan2(A[1, 0], A[0, 0])
    u = np.array([math.cos(half), math.sin(half)])
    glide = float(t @ u)
    p0 = 0.5 * (t - glide * u)             # a point of the axis
    return A, t, (math.degrees(half) % 180, abs(glide), p0, u)


def paired_fraction(frags, motion, tol=3):
    """area fraction of S = m(P_k) n R(P_k) that g maps onto itself piece by piece.
    A piece is the whole intersection of one tile of each level (its fragments taken together,
    so that a piece pinched at a point counts once however it is split); it is paired if g
    sends its centroid to the centroid of a piece of the same area."""
    A, t, _ = exchange_map(motion)
    pieces = {}
    for f in frags:
        if f['child'] != 0: continue
        p = pieces.setdefault((f['i'], f['j']), [0.0, 0.0, 0.0])
        p[0] += f['area']; p[1] += f['area'] * f['cx']; p[2] += f['area'] * f['cy']
    if not pieces: return float('nan'), 0.0
    P = [(a, mx / a, my / a) for a, mx, my in pieces.values()]
    have = {}
    for a, x, y in P:
        have.setdefault((round(x, tol), round(y, tol)), []).append(a)
    hit = 0.0
    e = 10.0 ** -tol
    for a, x, y in P:
        gx, gy = A @ np.array([x, y]) + t
        if any(abs(b - a) < 1e-6 for ex in (-e, 0, e) for ey in (-e, 0, e)
               for b in have.get((round(gx + ex, tol), round(gy + ey, tol)), ())):
            hit += a
    tot = sum(a for a, _, _ in P)
    return hit / tot, tot


def stats(k, motion):
    fr = so.overlap(k, motion)
    pf, areaS = paired_fraction(fr, motion)
    keys = {f['key'] for f in fr}
    _, _, (axis, glide, _, _) = exchange_map(motion)
    return dict(k=k, angle=motion[0], dx=motion[1], dy=motion[2], axis=round(axis, 3), glide=round(glide, 6),
        fragments=len(fr), classes=len(keys), paired_fraction=None if pf != pf else round(pf, 5),
        area_S=round(areaS, 4), area_overlap=round(sum(f['area'] for f in fr), 4),
        shortest_edge=min((l for f in fr for l, _ in f['key']), default=None),
        turns_all_30=all(abs(t / 30 - round(t / 30)) < 1e-3 for f in fr for _, t in f['key']))


# ------------------------------------------------------------------ sweeps ----
def grid_sweep(k=1, half=3.0, step=0.1):
    xs = np.round(np.arange(-half, half + 1e-9, step), 6)
    P = np.full((len(xs), len(xs)), np.nan); N = np.zeros_like(P); C = np.zeros_like(P)
    for iy, dy in enumerate(xs):
        for ix, dx in enumerate(xs):
            s = stats(k, (0.0, float(dx), float(dy)))
            P[iy, ix] = np.nan if s['paired_fraction'] is None else s['paired_fraction']
            N[iy, ix] = s['fragments']; C[iy, ix] = s['classes']
    return xs, P, N, C

def line_sweeps(k=2, half=3.0, step=0.05):
    xs = np.round(np.arange(-half, half + 1e-9, step), 6)
    along = [stats(k, (0.0, float(x), 0.0)) for x in xs]       # shift across the axis: glide 0
    across = [stats(k, (0.0, 0.0, float(y))) for y in xs]      # shift along the axis: glide |dy|
    return xs, along, across

def special_offsets(k=2, n_random=24, seed=1):
    """no offset, the 12 unit steps of the tile edges, and random shifts of the same size"""
    rng = np.random.default_rng(seed)
    rows = [dict(kind='none', **stats(k, (0.0, 0.0, 0.0)))]
    for j in range(12):
        a = math.radians(30 * j)
        rows.append(dict(kind='edge step', **stats(k, (0.0, math.cos(a), math.sin(a)))))
    for _ in range(n_random):
        a = rng.uniform(0, 2 * math.pi)
        rows.append(dict(kind='random', **stats(k, (0.0, math.cos(a), math.sin(a)))))
    return rows

def rotation_cases(k=2):
    cases = [(0, 0, 0), (30, 0, 0), (17, 0, 0), (90, 0, 0), (0, 1.3, 0), (0, 0, 1.3), (17, 0.8, -0.4)]
    return [stats(k, tuple(float(v) for v in c)) for c in cases]


# ------------------------------------------------------------------- check ----
def check(verbose=True):
    say = print if verbose else (lambda *a: None)
    for k in (1, 2):
        for m in ((0, 0, 0), (0, 0.7, 0), (0, -2.15, 0), (30, 0, 0), (17, 0, 0), (211, 0, 0)):
            s = stats(k, tuple(float(v) for v in m))
            assert s['glide'] < 1e-9 and s['paired_fraction'] == 1.0, s
        for m in ((0, 0, 0.7), (0, 0.4, -1.1), (17, 0.8, -0.4)):
            s = stats(k, tuple(float(v) for v in m))
            assert s['glide'] > 1e-3 and s['paired_fraction'] < 1.0, s
        say(f'k={k}: paired part fully symmetric for glide 0, not for glide > 0')
    # fragments exist for every motion tried: opposite handedness does not depend on m
    assert all(stats(1, (0.0, float(x), float(y)))['fragments'] > 0 for x in (-2, 0.33, 2) for y in (-2, 0.41, 2))
    say('fragments at every offset tried')


# ------------------------------------------------------------------ figure ----
def figure(grid, lines, special, out=None):
    plt = so._style()
    from matplotlib.patches import Patch
    xs, P, N, C = grid
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.75)
    ext = [xs[0] - 0.05, xs[-1] + 0.05, xs[0] - 0.05, xs[-1] + 0.05]
    # a: paired fraction over the shift plane
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(P, origin='lower', extent=ext, cmap='viridis', vmin=0, vmax=1, interpolation='nearest')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label('paired fraction of S', fontsize=8)
    ax.set_xlabel('shift dx (tile edges)'); ax.set_ylabel('shift dy')
    ax.set_title('Paired only on dy = 0')
    # b: number of fragments
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(N, origin='lower', extent=ext, cmap='magma', interpolation='nearest')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label('fragments', fontsize=8)
    ax.plot(0, 0, marker='+', color='w', ms=7, mew=1)
    ax.set_xlabel('shift dx'); ax.set_ylabel('shift dy')
    ax.set_title('Fragments at every shift')
    # c: an example, shift across the axis
    ax = fig.add_subplot(gs[0, 2])
    m = (0.0, 1.6, 0.0)
    fr = so.overlap(1, m)
    so._fills(ax, fr, lambda f: so.C_UNPAIRED if f['child'] else (so.C_LEFT if f['cx'] < m[1] / 2 else so.C_RIGHT))
    so._outlines(ax, [(l, so.moved(V, m)) for l, V in so.patch(1)], so.C_OLD, 0.7, zorder=3)
    so._outlines(ax, so.patch(2), so.C_NEW, 0.5)
    Pm = np.vstack([so.moved(V, m) for _, V in so.patch(1)])
    ax.set_xlim(Pm[:, 0].min() - 4.5, Pm[:, 0].max() + 1); ax.set_ylim(Pm[:, 1].min() - 1, Pm[:, 1].max() + 1)
    ax.plot([m[1] / 2] * 2, ax.get_ylim(), color='k', lw=0.6, ls=(0, (4, 3)), zorder=4)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('dx = 1.6: axis at x = 0.8')
    # d, e: line cuts at k = 2
    lx, along, across = lines
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(lx, [s['paired_fraction'] for s in along], color=so.C_LEFT, lw=1.2)
    ax.plot(lx, [s['paired_fraction'] for s in across], color=so.C_UNPAIRED, lw=1.2)
    ax.set_ylim(-0.03, 1.08); ax.set_xlabel('shift (tile edges)'); ax.set_ylabel('paired fraction of S')
    ax.text(lx[-1], 0.93, 'across the axis (dx)', color=so.C_LEFT, fontsize=8, ha='right', va='top')
    ax.text(lx[-1], 0.12, 'along the axis (dy)', color=so.C_UNPAIRED, fontsize=8, ha='right', va='bottom')
    ax.set_title('Step 2: same rule')
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(lx, [s['classes'] / s['fragments'] if s['fragments'] else np.nan for s in along], color=so.C_LEFT, lw=1.0)
    ax.plot(lx, [s['classes'] / s['fragments'] if s['fragments'] else np.nan for s in across], color=so.C_UNPAIRED, lw=1.0)
    ax.set_ylim(0, 1.05); ax.set_xlabel('shift (tile edges)'); ax.set_ylabel('classes / fragments')
    ax.set_title('Step 2: few repeats')
    # f: special offsets
    ax = fig.add_subplot(gs[1, 2])
    kinds = ['none', 'edge step', 'random']
    rng = np.random.default_rng(0)
    for j, kd in enumerate(kinds):
        v = [r['classes'] / r['fragments'] for r in special if r['kind'] == kd]
        ax.scatter(j + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color='#555555', alpha=0.7, lw=0)
        ax.plot([j - 0.25, j + 0.25], [np.median(v)] * 2, color='k', lw=1.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(['none\nn = 1', 'edge\n12', 'random\n24']); ax.set_xlabel('unit shift of level 2')
    ax.set_ylim(0, 1.05); ax.set_ylabel('classes / fragments'); ax.set_xlim(-0.5, 2.5)
    ax.set_title('No shift repeats most')
    letters = [ax for ax in fig.axes if ax.get_label() != '<colorbar>']
    for a, s in zip(letters, 'abcdef'): so._letter(a, s)
    out = out or os.path.join(so.OUTDIR, 'overlap_offset.png')
    fig.savefig(out); plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    os.makedirs(so.OUTDIR, exist_ok=True)
    check()
    if a.check: print('ok'); return
    grid = grid_sweep(1); lines = line_sweeps(2); special = special_offsets(2); rot = rotation_cases(2)
    xs, P, N, C = grid
    iy0 = int(np.argmin(np.abs(xs)))
    off = np.delete(P, iy0, axis=0)
    summary = dict(
        grid=dict(k=1, half=float(xs[-1]), step=float(xs[1] - xs[0]), offsets=int(P.size),
            min_fragments=int(N.min()), max_fragments=int(N.max()),
            paired_on_dy0_min=float(np.nanmin(P[iy0])), paired_off_dy0_max=float(np.nanmax(off)),
            paired_off_dy0_median=float(np.nanmedian(off))),
        lines_k2=dict(along=lines[1], across=lines[2]), special_k2=special, rotations_k2=rot)
    with open(os.path.join(so.OUTDIR, 'overlap_offset.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary['grid'], indent=1))
    for r in rot: print(r)
    for kd in ('none', 'edge step', 'random'):
        v = [r['classes'] / r['fragments'] for r in special if r['kind'] == kd]
        e = [r['shortest_edge'] for r in special if r['kind'] == kd]
        print(kd, 'n', len(v), 'classes/fragments median %.3f min %.3f max %.3f' % (np.median(v), min(v), max(v)),
              'shortest edge median %.4f' % np.median(e))
    print('wrote', figure(grid, lines, special))

if __name__ == '__main__':
    main()
