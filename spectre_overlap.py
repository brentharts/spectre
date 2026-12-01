#!/usr/bin/env python3
"""
Overlaps of consecutive substitution levels of the Spectre patch (matplotlib port
of the picture obtained from `make blender`, i.e.
`spectre_tiles_blender.py --iterations=1,2,3`, where the levels are drawn on top
of each other with no offset).  Notes: OVERLAP.md.

P_k is the level-k "Delta" patch of spectre.buildSpectreTiles (9, 71, 559, 4401,
34649 tiles for k = 1..5), unit edge.  Each substitution step applies the mirror
R: x -> -x, so the tiles of P_k and of P_(k+1) have opposite handedness, and
child 0 of P_(k+1) is the mirror image R(P_k) of P_k.

A *fragment* is a connected component of (tile of P_k) n (tile of P_(k+1)).
The overlap O_k = P_k n P_(k+1) splits into

    S_k = P_k n R(P_k)                 mirror-symmetric about x = 0 (paired part)
    U_k = P_k n (P_(k+1) minus R(P_k)) the rest (unpaired part)

USAGE
    python3 spectre_overlap.py --pair 1            # one-off figure, P_1 on P_2
    python3 spectre_overlap.py --levels 4          # table + figures for k = 1..4
    python3 spectre_overlap.py --check             # assertions only (k = 1..3)

Needs numpy, matplotlib, shapely.
"""
import sys, os, json, math, argparse
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path: sys.path.insert(0, _here)
import spectre

from shapely.geometry import Polygon
from shapely.strtree import STRtree

OUTDIR = os.path.join(_here, 'overlap_figs')
MIN_AREA = 1e-9         # fragments below this are edge contacts (see area_gap in the table)
TILE_AREA = 3 + 3 * math.sqrt(3)   # A(1,1) of tile_family.py

# colours (Okabe-Ito; safe for red-green colour blindness)
C_LEFT, C_RIGHT, C_UNPAIRED = '#0072B2', '#E69F00', '#CC79A7'
C_OLD, C_NEW = '#000000', '#9a9a9a'

_patch_cache = {}
def patch(k):
    """level-k Delta patch: list of (label, 14x2 vertices), unit edge"""
    if k not in _patch_cache:
        # as build_patch of spectre_tiles_cylinder.py, but without its rounding to 6
        # decimals, which leaves slivers of area ~1e-7 where edges of the two levels coincide
        tiles = spectre.buildSpectreTiles(k, 10, 10)
        out = []
        def collect(T, label):
            pts = spectre.Mystic_SPECTRE_POINTS if label == 'Gamma2' else spectre.SPECTRE_POINTS
            out.append((label, (pts.dot(T[:, :2].T) + T[:, 2]) * 0.1))
        tiles['Delta'].forEachTile(collect)
        _patch_cache[k] = out
    return _patch_cache[k]


# ------------------------------------------------------------ isometries ----
_BASE = None
def tile_motion(V):
    """(A, t, residual) with V = BASE.A^T + t; det A = +1 or -1 is the handedness"""
    global _BASE
    if _BASE is None:
        _BASE = spectre.get_spectre_points(10.0, 10.0) * 0.1
    X = np.c_[_BASE, np.ones(len(_BASE))]
    sol, *_ = np.linalg.lstsq(X, V, rcond=None)
    return sol[:2].T, sol[2], float(np.abs(X @ sol - V).max())

def handedness(k):
    return sorted({int(round(np.linalg.det(tile_motion(V)[0]))) for _, V in patch(k)})

def glide(Va, Vb):
    """the opposite isometry g with g(tile a) = tile b is a glide reflection:
    returns (axis angle in degrees mod 180, glide length); glide 0 = pure mirror"""
    Aa, ta, _ = tile_motion(Va)
    Ab, tb, _ = tile_motion(Vb)
    A = Ab @ np.linalg.inv(Aa)
    t = tb - A @ ta
    ang = 0.5 * math.atan2(A[1, 0], A[0, 0])
    u = np.array([math.cos(ang), math.sin(ang)])
    return round(math.degrees(ang) % 180, 3) % 180, round(abs(float(t @ u)), 6)


# ------------------------------------------------- congruence class keys ----
def ring_key(coords):
    """((length, turn), ...) of a counter-clockwise ring, collinear points removed,
    minimal over cyclic rotations: equal keys <=> congruent by a proper motion"""
    P = np.asarray(coords, float)
    if np.allclose(P[0], P[-1]): P = P[:-1]
    # clean what the float intersection leaves behind: repeated points, points on the
    # line through their neighbours (including zero-width spikes)
    P = [p for p in P]
    changed = True
    while changed and len(P) >= 3:
        changed = False
        for i in range(len(P)):
            a, p, b = P[i - 1], P[i], P[(i + 1) % len(P)]
            d = b - a; L = np.hypot(*d)
            off = 0.0 if L < 1e-6 else abs(d[0] * (p - a)[1] - d[1] * (p - a)[0]) / L
            if np.hypot(*(p - a)) < 1e-6 or off < 1e-7:
                del P[i]; changed = True; break
    if len(P) < 3: return None
    P = np.array(P)
    n = len(P)
    e = np.roll(P, -1, axis=0) - P
    cross = e[:, 0] * np.roll(e, -1, axis=0)[:, 1] - e[:, 1] * np.roll(e, -1, axis=0)[:, 0]
    dot = (e * np.roll(e, -1, axis=0)).sum(1)
    turn = np.degrees(np.arctan2(cross, dot))            # turn at vertex i+1
    corner = np.abs(turn) > 1e-3
    idx = np.where(corner)[0]                            # edges ending in a real corner
    if len(idx) < 3: return None
    # merge collinear edges: length from corner to corner
    V = P[(idx + 1) % n]
    L = np.hypot(*(np.roll(V, -1, axis=0) - V).T)
    T = np.roll(turn[idx], -1)                           # turn at the end of each merged edge
    seq = [(round(float(l), 4), round(float(t), 2)) for l, t in zip(L, T)]
    return min(tuple(seq[i:] + seq[:i]) for i in range(len(seq)))

def mirror_key(key):
    L = [l for l, _ in key]; T = [t for _, t in key]
    n = len(key)
    seq = [(L[(n - 1 - i) % n], T[(n - 2 - i) % n]) for i in range(n)]
    return min(tuple(seq[i:] + seq[:i]) for i in range(n))


# ----------------------------------------------------------------- overlap ----
def child_of(k, j):
    """index 0..7 of the level-k child of P_(k+1) that holds tile j (tile order of forEachTile)"""
    n = len(patch(k))
    return min(j // n, 7)

_tree_cache = {}
def moved(V, motion):
    """apply motion = (angle in degrees about the origin, dx, dy) to Nx2 points"""
    if motion is None: return V
    ang, dx, dy = motion
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    return V @ np.array([[c, s], [-s, c]]) + np.array([dx, dy])

def overlap(k, motion=None):
    """fragments of m(P_k) n P_(k+1): list of dicts.  motion m = (angle, dx, dy) moves the
    older level before it is laid on the newer one; None is the picture of `make blender`"""
    A, B = patch(k), patch(k + 1)
    if k not in _tree_cache:
        PB = [Polygon(V) for _, V in B]
        _tree_cache[k] = (PB, STRtree(PB))
    PB, tree = _tree_cache[k]
    out = []
    dropped = 0.0
    for i, (_, Va) in enumerate(A):
        pa = Polygon(moved(Va, motion))
        for j in tree.query(pa):
            j = int(j)
            inter = pa.intersection(PB[j])
            if inter.is_empty: continue
            geoms = getattr(inter, 'geoms', [inter])
            for g in geoms:
                if g.geom_type != 'Polygon': continue
                if g.area < MIN_AREA:
                    dropped = max(dropped, g.area); continue
                assert len(g.interiors) == 0
                ring = np.array(g.exterior.coords)
                if not g.exterior.is_ccw: ring = ring[::-1]
                key = ring_key(ring)
                if key is None: dropped = max(dropped, g.area); continue
                mk = mirror_key(key)
                out.append(dict(i=i, j=j, child=child_of(k, j), poly=g, area=g.area,
                    cx=g.centroid.x, cy=g.centroid.y, key=key, mkey=mk, achiral=(key == mk)))
    overlap.max_dropped = dropped
    return out

def frag_set(frags, mirror=False):
    """multiset fingerprint of the fragments as point sets: (centroid, area), optionally mirrored in x = 0"""
    s = -1.0 if mirror else 1.0
    return sorted((round(s * f['cx'], 3) + 0.0, round(f['cy'], 3) + 0.0, round(f['area'], 4)) for f in frags)

def is_subset(small, big):
    from collections import Counter
    a, b = Counter(small), Counter(big)
    return all(b[x] >= n for x, n in a.items())


# ------------------------------------------------------------------ checks ----
def tile_fingerprint(tiles, mirror=False):
    s = -1.0 if mirror else 1.0
    return sorted((round(s * V[:, 0].mean(), 4) + 0.0, round(V[:, 1].mean(), 4) + 0.0) for _, V in tiles)

def check(kmax=3, verbose=True):
    """the structural statements of OVERLAP.md, asserted on the geometry"""
    say = print if verbose else (lambda *a: None)
    frs = {}
    for k in range(1, kmax + 1):
        n = len(patch(k))
        hk, hk1 = handedness(k), handedness(k + 1)
        assert len(hk) == 1 and len(hk1) == 1 and hk[0] == -hk1[0]
        say(f'k={k}: handedness of P_{k} is {hk[0]:+d}, of P_{k+1} is {hk1[0]:+d}')
        # child 0 of P_(k+1) is the mirror image of P_k in the line x = 0
        assert tile_fingerprint(patch(k + 1)[:n]) == tile_fingerprint(patch(k), mirror=True)
        say(f'k={k}: first {n} tiles of P_{k+1} = R(P_{k})')
        if k + 2 <= kmax + 1:
            assert is_subset(tile_fingerprint(patch(k)), tile_fingerprint(patch(k + 2)))
            say(f'k={k}: P_{k} is a sub-patch of P_{k+2}')
        frs[k] = overlap(k)
        S = [f for f in frs[k] if f['child'] == 0]
        assert frag_set(S) == frag_set(S, mirror=True)
        say(f'k={k}: the {len(S)} fragments of S_{k} are invariant under x -> -x')
        # tiling: fragment areas add up to the area of P_k covered by P_(k+1)
    for k in range(1, kmax):
        O, S1 = frs[k], [f for f in frs[k + 1] if f['child'] == 0]
        assert is_subset(frag_set(O, mirror=True), frag_set(frs[k + 1]))
        assert is_subset(frag_set(O), frag_set(S1)) and is_subset(frag_set(O, mirror=True), frag_set(S1))
        say(f'k={k}: R(O_{k}) is contained in O_{k+1}; O_{k} and R(O_{k}) are contained in S_{k+1}')
    return frs


# ------------------------------------------------------------------- table ----
def level_row(k, frags):
    S = [f for f in frags if f['child'] == 0]
    U = [f for f in frags if f['child'] != 0]
    n = len(patch(k))
    areaP = n * TILE_AREA
    keys = {f['key'] for f in frags}
    refl = {min(f['key'], f['mkey']) for f in frags}
    achiral = {f['key'] for f in frags if f['achiral']}
    turns = sorted({abs(t) for f in frags for _, t in f['key']})
    pure = sum(1 for f in S if glide(patch(k)[f['i']][1], patch(k + 1)[f['j']][1])[1] < 1e-6)
    return dict(k=k, tiles_old=n, tiles_new=len(patch(k + 1)),
        fragments=len(frags), paired=len(S), unpaired=len(U),
        area_old=round(areaP, 4), area_paired=round(sum(f['area'] for f in S), 4),
        area_unpaired=round(sum(f['area'] for f in U), 4),
        frac_paired=round(sum(f['area'] for f in S) / areaP, 5),
        frac_unpaired=round(sum(f['area'] for f in U) / areaP, 5),
        classes=len(keys), classes_up_to_mirror=len(refl), achiral_classes=len(achiral),
        achiral_fragments=sum(1 for f in frags if f['achiral']),
        paired_on_axis=pure, corner_turns=turns,
        shortest_edge=min(l for f in frags for l, _ in f['key']),
        max_corners=max(len(f['key']) for f in frags),
        min_area=round(min(f['area'] for f in frags), 6))

def print_table(rows):
    cols = ['k', 'tiles_old', 'tiles_new', 'fragments', 'paired', 'unpaired', 'frac_paired',
            'frac_unpaired', 'classes', 'classes_up_to_mirror', 'achiral_classes', 'achiral_fragments']
    print('  '.join(cols))
    for r in rows:
        print('  '.join(str(r[c]).rjust(len(c)) for c in cols))


# ----------------------------------------------------------------- figures ----
def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
        'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
        'axes.titleweight': 'normal', 'axes.titlelocation': 'left',
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'savefig.dpi': 300, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans'})
    return plt

def _outlines(ax, tiles, color, lw, zorder=2):
    from matplotlib.collections import PolyCollection
    ax.add_collection(PolyCollection([V for _, V in tiles], facecolors='none',
        edgecolors=color, linewidths=lw, zorder=zorder, joinstyle='round'))

def _fills(ax, frags, color_of, zorder=1, alpha=1.0):
    from matplotlib.collections import PolyCollection
    ax.add_collection(PolyCollection([np.array(f['poly'].exterior.coords) for f in frags],
        facecolors=[color_of(f) for f in frags], edgecolors='none', zorder=zorder, alpha=alpha))

def _frame(ax, tiles, pad=0.6):
    P = np.vstack([V for _, V in tiles])
    ax.set_xlim(P[:, 0].min() - pad, P[:, 0].max() + pad)
    ax.set_ylim(P[:, 1].min() - pad, P[:, 1].max() + pad)
    ax.set_aspect('equal'); ax.axis('off')

def _letter(ax, s):
    ax.annotate(s, xy=(0, 1), xycoords='axes fraction', xytext=(-5, 6), textcoords='offset points',
        fontsize=10, fontweight='bold', ha='right', va='baseline')

def side_colour(f):
    if f['child'] != 0: return C_UNPAIRED
    return C_LEFT if f['cx'] < 0 else C_RIGHT

def figure_pair(k=1, frags=None, out=None):
    """one-off: P_k drawn on P_(k+1); the fragments; paired / unpaired fills"""
    plt = _style()
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    frags = frags if frags is not None else overlap(k)
    A, B = patch(k), patch(k + 1)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.3), gridspec_kw=dict(wspace=0.12))
    lwA, lwB = (0.9, 0.6) if k == 1 else (0.5, 0.35)
    # a: the two levels
    _outlines(axs[0], B, C_NEW, lwB); _outlines(axs[0], A, C_OLD, lwA, zorder=3)
    _frame(axs[0], B)
    axs[0].set_title(f'Level {k} on level {k+1}, no offset')
    axs[0].legend(handles=[Line2D([], [], color=C_OLD, lw=1.2, label=f'level {k}: {len(A)} tiles'),
        Line2D([], [], color=C_NEW, lw=1.2, label=f'level {k+1}: {len(B)} tiles')],
        loc='upper center', bbox_to_anchor=(0.5, 0.02), handlelength=1.2)
    # b, c: zoom on the overlap
    for ax in axs[1:]:
        _outlines(ax, B, C_NEW, lwB * 1.4); _outlines(ax, A, C_OLD, lwA * 1.3, zorder=3)
        _frame(ax, A, pad=3.2 if k == 1 else 4)
    Sx = max(abs(f['cx']) for f in frags if f['child'] == 0) + 1.2
    y0, y1 = axs[1].get_ylim()
    for ax in axs[1:]:
        ax.set_xlim(-Sx - 2.5, max(ax.get_xlim()[1], Sx + 2.5))
    _fills(axs[1], frags, side_colour)
    axs[1].plot([0, 0], [y0, y1], color='k', lw=0.6, ls=(0, (4, 3)), zorder=4)
    nS = sum(1 for f in frags if f['child'] == 0)
    axs[1].set_title(f'{nS} paired, {len(frags)-nS} unpaired')
    axs[1].legend(handles=[Patch(color=C_LEFT, label='paired, left of the axis'),
        Patch(color=C_RIGHT, label='paired, right (mirror image)'),
        Patch(color=C_UNPAIRED, label='unpaired'),
        Line2D([], [], color='k', lw=0.6, ls=(0, (4, 3)), label='mirror axis x = 0')],
        loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=1, handlelength=1.2)
    # c: achiral fragments
    _fills(axs[2], [f for f in frags if f['achiral']], lambda f: '#009E73')
    _fills(axs[2], [f for f in frags if not f['achiral']], lambda f: '#dddddd')
    nA = sum(1 for f in frags if f['achiral'])
    axs[2].set_title(f'{nA} achiral fragments')
    axs[2].legend(handles=[Patch(color='#009E73', label='achiral fragment'),
        Patch(color='#dddddd', label='chiral fragment')],
        loc='upper center', bbox_to_anchor=(0.5, 0.02), handlelength=1.2)
    for ax, s in zip(axs, 'abc'): _letter(ax, s)
    out = out or os.path.join(OUTDIR, f'overlap_{k}_{k+1}.png')
    fig.savefig(out); plt.close(fig)
    return out

def figure_levels(frs, out=None):
    """the overlap of each consecutive pair of levels, paired / unpaired fills"""
    plt = _style()
    from matplotlib.patches import Patch
    ks = sorted(frs)
    fig, axs = plt.subplots(1, len(ks), figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.05))
    for ax, k in zip(np.atleast_1d(axs), ks):
        lw = {1: 0.6, 2: 0.3, 3: 0.12}.get(k, 0.05)
        _fills(ax, frs[k], side_colour)
        if k <= 3: _outlines(ax, patch(k), C_OLD, lw, zorder=3)
        P = np.vstack([V for _, V in patch(k)])
        m = max(abs(P[:, 0]).max(), 1) + 1
        ax.set_xlim(-m, m); ax.set_ylim(P[:, 1].min() - 1, P[:, 1].max() + 1)
        ax.plot([0, 0], ax.get_ylim(), color='k', lw=0.5, ls=(0, (4, 3)), zorder=4)
        ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(f'step {k}: levels {k}, {k+1}')
    fig.legend(handles=[Patch(color=C_LEFT, label='paired, left of the axis'),
        Patch(color=C_RIGHT, label='paired, right (mirror image)'),
        Patch(color=C_UNPAIRED, label='unpaired: no mirror partner at this step')],
        loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.2))
    out = out or os.path.join(OUTDIR, 'overlap_levels.png')
    fig.savefig(out); plt.close(fig)
    return out

def figure_arrow(rows, frs, out=None):
    """what grows along the sequence: counts, classes, and the late arrival of the mirror partner"""
    plt = _style()
    from matplotlib.patches import Patch
    ks = [r['k'] for r in rows]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 1.15], wspace=0.5))
    ax = axs[0]
    for key, c, lab in (('paired', C_LEFT, 'paired'), ('unpaired', C_UNPAIRED, 'unpaired')):
        ax.plot(ks, [r[key] for r in rows], '-o', color=c, ms=4, lw=1.2)
        ax.text(ks[-1] + 0.12, rows[-1][key], lab, color=c, va='center', fontsize=8)
    ax.set_yscale('log'); ax.set_xticks(ks); ax.set_xlim(ks[0] - 0.3, ks[-1] + 1.3)
    ax.set_xlabel('step k (level k on level k+1)'); ax.set_ylabel('fragments')
    ax.set_title('Both parts grow')
    ax = axs[1]
    for key, c, lab in (('frac_paired', C_LEFT, 'paired'), ('frac_unpaired', C_UNPAIRED, 'unpaired')):
        ax.plot(ks, [r[key] for r in rows], '-o', color=c, ms=4, lw=1.2)
        ax.text(ks[-1] + 0.12, rows[-1][key], lab, color=c, va='center', fontsize=8)
    ax.set_xticks(ks); ax.set_xlim(ks[0] - 0.3, ks[-1] + 1.3); ax.set_ylim(0, None)
    ax.set_xlabel('step k'); ax.set_ylabel('fraction of the area of level k')
    ax.set_title('Unpaired share near 0.5 for k ≥ 2')
    # c: step 1 unpaired fragments, and where they sit at step 2
    ax = axs[2]
    k = ks[0]
    if k + 1 in frs:
        U = [f for f in frs[k] if f['child'] != 0]
        S1 = [f for f in frs[k + 1] if f['child'] == 0]
        cu = {(round(f['cx'], 3), round(f['cy'], 3)) for f in U}
        cm = {(round(-f['cx'], 3) + 0.0, round(f['cy'], 3)) for f in U}
        hit = [f for f in S1 if (round(f['cx'], 3), round(f['cy'], 3)) in cu]
        par = [f for f in S1 if (round(f['cx'], 3), round(f['cy'], 3)) in cm]
        _fills(ax, S1, lambda f: '#e4e4e4')
        _fills(ax, hit, lambda f: C_UNPAIRED, zorder=2)
        _fills(ax, par, lambda f: '#009E73', zorder=2)
        _outlines(ax, patch(k), C_OLD, 0.5, zorder=3)
        P = np.vstack([V for _, V in patch(k)])
        m = abs(P[:, 0]).max() + 1.5
        ax.set_xlim(-m, m); ax.set_ylim(P[:, 1].min() - 1.5, P[:, 1].max() + 1.5)
        ax.plot([0, 0], ax.get_ylim(), color='k', lw=0.5, ls=(0, (4, 3)), zorder=4)
        ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(f'Step {k+1} supplies the partners')
        ax.legend(handles=[Patch(color=C_UNPAIRED, label=f'unpaired at step {k}'),
            Patch(color='#009E73', label=f'its mirror image, new at step {k+1}'),
            Patch(color='#e4e4e4', label=f'rest of the paired part, step {k+1}')],
            loc='upper center', bbox_to_anchor=(0.5, 0.03), handlelength=1.2)
    for ax, s in zip(axs, 'abc'): _letter(ax, s)
    out = out or os.path.join(OUTDIR, 'overlap_arrow.png')
    fig.savefig(out); plt.close(fig)
    return out


# -------------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pair', type=int, help='one-off figure of level K drawn on level K+1')
    ap.add_argument('--levels', type=int, help='table, json and figures for steps 1..N (N = 4 reaches level 5)')
    ap.add_argument('--check', action='store_true', help='assertions only, steps 1..3')
    a = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    if a.check:
        check(3); print('ok'); return
    if a.pair:
        fr = overlap(a.pair)
        print_table([level_row(a.pair, fr)])
        print('wrote', figure_pair(a.pair, fr))
    if a.levels:
        frs = check(a.levels)
        rows = []
        for k in sorted(frs):
            rows.append(level_row(k, frs[k]))
        print_table(rows)
        print('largest discarded sliver (float noise): area %.1e' % overlap.max_dropped)
        with open(os.path.join(OUTDIR, 'overlap_by_k.json'), 'w') as f:
            json.dump(rows, f, indent=1)
        print('wrote', figure_pair(1, frs[1]))
        print('wrote', figure_levels({k: frs[k] for k in frs if k <= 4}))
        print('wrote', figure_arrow(rows, frs))
    if not (a.pair or a.levels):
        ap.print_help()

if __name__ == '__main__':
    main()
