#!/usr/bin/env python3
"""
Matplotlib-only replacement for the lattice/SIMPLE_DEFORM bend in
spectre_tiles_blender.py:build_tiles (no Blender needed).

The Blender code lays the patch in the XZ plane (tile-y is Blender Z) and bends
it with a SIMPLE_DEFORM 'BEND' about Z.  So tile-x is wrapped around a cylinder
whose axis is tile-y, and the whole patch width W (in x) is spread over the bend
angle theta.  Radius R = W / theta, so theta = 360 means the circumference equals
the patch width.  For theta > 360 the patch wraps onto itself.

    phi = theta * (x - xmin) / W
    X,Y,Z = R cos(phi), R sin(phi), y

Equivalent flat picture: the plane modulo a translation T = W*360/theta, i.e.
copies P + i*T of the patch laid side by side.  Overlapping copies are what the
cylinder sees as layers.  "Pentagons" are detected as enclosed gaps (holes) in
the union of those copies whose outline has 5 corners.

USAGE
    python3 spectre_tiles_cylinder.py --theta 433.3 [-k 3] [--out cyl.png]
    python3 spectre_tiles_cylinder.py --sweep 360 900 0.25      # table of holes
    python3 spectre_tiles_cylinder.py --find 360 900 0.05       # pentagon windows
    python3 spectre_tiles_cylinder.py --first 360 900           # first pentagon

--sweep/--find/--first need shapely (pip install shapely); --theta only needs
numpy+matplotlib (shapely adds the pentagon highlight if present).
NOTE: theta here is the total wrap of the *patch*.  In Blender the angle is
relative to the lattice's own width, so only equals this if the lattice spans
the patch in x.
"""
import sys, os, argparse, math
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path: sys.path.insert(0, _here)
import spectre

try:
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from shapely import affinity
    import shapely
except ImportError:
    shapely = None


# ---------------------------------------------------------------- patch ----
def build_patch(k=3, a=10, b=10, rotation=30, scale=0.1):
    """list of (label, Nx2 vertices) -- same tiles/scale as plotVertices in the blender script"""
    tiles = spectre.buildSpectreTiles(k, a, b, rotation=rotation)
    out = []
    def collect(T, label):
        pts = spectre.Mystic_SPECTRE_POINTS if label == "Gamma2" else spectre.SPECTRE_POINTS
        out.append((label, np.round((pts.dot(T[:, :2].T) + T[:, 2]) * scale, 6)))
    tiles["Delta"].forEachTile(collect)
    return out


def patch_extent(tiles):
    allp = np.vstack([p for _, p in tiles])
    return allp[:, 0].min(), allp[:, 0].max(), allp[:, 1].min(), allp[:, 1].max()


# ----------------------------------------------------------------- wrap ----
def wrap3d(P, theta_deg, x0, W, dense=8):
    """bend Nx2 polygon (closed) onto the cylinder; edges densified so they follow the surface"""
    Q = np.vstack([P, P[:1]])
    pts = [Q[i] + (Q[i + 1] - Q[i]) * t for i in range(len(P)) for t in np.linspace(0, 1, dense, endpoint=False)]
    pts = np.array(pts)
    th = math.radians(theta_deg)
    R = W / th
    phi = th * (pts[:, 0] - x0) / W
    return np.c_[R * np.cos(phi), R * np.sin(phi), pts[:, 1]]


# ------------------------------------------------------- hole detection ----
def _need_shapely():
    if shapely is None:
        sys.exit("this mode needs shapely:  pip install shapely")

def patch_union(tiles):
    _need_shapely()
    return unary_union([Polygon(p).buffer(1e-5, join_style=2) for _, p in tiles])

def n_corners(ring, tol=1e-3):
    return len(Polygon(ring).simplify(tol).exterior.coords) - 1

def holes_at(U, x0, W, theta_deg, min_area=1e-4):
    """enclosed gaps of the cylinder at total wrap theta -> (T, [(area, corners, Polygon in unrolled coords)])"""
    T = W * 360.0 / theta_deg
    N = int(math.ceil(W / T)) + 1
    V = unary_union([affinity.translate(U, i * T, 0) for i in range(-N, N + 1)])
    res = []
    for p in ([V] if V.geom_type == 'Polygon' else list(V.geoms)):
        for r in p.interiors:
            h = Polygon(r)
            if x0 <= h.centroid.x < x0 + T and h.area > min_area:   # one period of the cylinder
                res.append((h.area, n_corners(r), h))
    return T, res

def has_pentagon(U, x0, W, theta, min_area=0.05):
    return any(c == 5 and a > min_area for a, c, _ in holes_at(U, x0, W, theta)[1])

def find_windows(U, x0, W, lo, hi, step):
    ths = np.arange(lo, hi, step)
    on = [has_pentagon(U, x0, W, t) for t in ths]
    wins, i = [], 0
    while i < len(ths):
        if on[i]:
            j = i
            while j + 1 < len(ths) and on[j + 1]: j += 1
            wins.append((ths[i], ths[j])); i = j + 1
        else:
            i += 1
    return wins

def refine_birth(U, x0, W, lo, hi, iters=30):
    """bisect (lo has no pentagon, hi has one) to the angle where it first appears"""
    for _ in range(iters):
        mid = (lo + hi) / 2
        if has_pentagon(U, x0, W, mid): hi = mid
        else: lo = mid
    return hi


# ------------------------------------------------------------- plotting ----
def render(tiles, theta, out, zoom=True):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    x0, x1, y0, y1 = patch_extent(tiles)
    W = x1 - x0
    T = W * 360.0 / theta
    ncopies = int(math.ceil(theta / 360.0)) + 1
    cols = plt.cm.tab10
    pent = []
    if shapely is not None:
        U = patch_union(tiles)
        _, res = holes_at(U, x0, W, theta)
        pent = [h for a, c, h in res if c == 5 and a > 0.05]

    fig = plt.figure(figsize=(20, 7) if zoom and pent else (14, 7))
    ncol = 3 if zoom and pent else 2

    # 1. flat view: copies of the patch shifted by the circumference T
    ax = fig.add_subplot(1, ncol, 1)
    for i in range(ncopies):
        ax.add_collection(PolyCollection([p + [i * T, 0] for _, p in tiles], facecolors='none',
                                         edgecolors=cols(i), lw=0.5, alpha=0.8))
    for h in pent:
        x, y = h.exterior.xy; ax.fill(x, y, color='red', zorder=5)
    ax.set_xlim(x0 - 2, x1 + T * (ncopies - 1) + 2); ax.set_ylim(y0 - 2, y1 + 2)
    ax.set_aspect('equal')
    ax.set_title(f'unrolled: patch copies shifted by T={T:.3f}\n(theta={theta:g}°, W={W:.2f})')

    # 2. cylinder
    ax3 = fig.add_subplot(1, ncol, 2, projection='3d')
    for _, p in tiles:
        ax3.add_collection3d(Poly3DCollection([wrap3d(p, theta, x0, W, dense=4)], facecolors=(1, 1, 1, 0.15),
                                              edgecolors=(0.1, 0.1, 0.4, 0.6), linewidths=0.3))
    for h in pent:
        ax3.add_collection3d(Poly3DCollection([wrap3d(np.array(h.exterior.coords)[:-1], theta, x0 + 0, W)],
                                              facecolors='red', edgecolors='red', zorder=10))
    R = W / math.radians(theta)
    ax3.set_xlim(-R, R); ax3.set_ylim(-R, R); ax3.set_zlim(y0, y1)
    ax3.set_box_aspect((2 * R, 2 * R, y1 - y0))
    ax3.view_init(elev=15, azim=-60)
    ax3.set_title(f'cylinder R={R:.2f}, {theta:g}°')

    # 3. zoom on first pentagon
    if zoom and pent:
        axz = fig.add_subplot(1, ncol, 3)
        c = pent[0].centroid; r = 6
        for i in range(-1, ncopies + 1):
            polys = [p + [i * T, 0] for _, p in tiles]
            axz.add_collection(PolyCollection(polys, facecolors=[(*cols(i % 10)[:3], 0.15)] * len(polys),
                                              edgecolors=cols(i % 10), lw=1.0))
        for h in pent:
            x, y = h.exterior.xy; axz.fill(x, y, color='red', zorder=5)
        axz.set_xlim(c.x - r, c.x + r); axz.set_ylim(c.y - r, c.y + r); axz.set_aspect('equal')
        axz.set_title(f'zoom: pentagon gap (area {pent[0].area:.3f})')

    fig.tight_layout()
    fig.savefig(out, dpi=90)
    print('wrote', out)


# ----------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-k', '--iterations', type=int, default=3)
    ap.add_argument('--rotation', type=int, default=30)
    ap.add_argument('--theta', type=float, help='total wrap angle in degrees; renders a picture')
    ap.add_argument('--out', default='spectre_cylinder.png')
    ap.add_argument('--sweep', nargs=3, type=float, metavar=('LO', 'HI', 'STEP'))
    ap.add_argument('--find', nargs=3, type=float, metavar=('LO', 'HI', 'STEP'))
    ap.add_argument('--first', nargs=2, type=float, metavar=('LO', 'HI'))
    args = ap.parse_args()

    tiles = build_patch(args.iterations, rotation=args.rotation)
    x0, x1, y0, y1 = patch_extent(tiles)
    W = x1 - x0
    print(f'k={args.iterations}: {len(tiles)} tiles, patch width W={W:.4f}, height={y1 - y0:.4f}')

    if args.theta:
        render(tiles, args.theta, args.out)

    if args.sweep or args.find or args.first:
        U = patch_union(tiles)

    if args.sweep:
        lo, hi, st = args.sweep
        for th in np.arange(lo, hi, st):
            T, res = holes_at(U, x0, W, th)
            print(f'{th:8.2f} T={T:7.3f} holes={len(res):2d} corners={sorted(c for _, c, _ in res)}')

    if args.find:
        for a, b in find_windows(U, x0, W, *args.find):
            print(f'pentagon present {a:8.2f} .. {b:8.2f}')

    if args.first:
        lo, hi = args.first
        step = 0.25
        ths = np.arange(lo, hi, step)
        for th in ths:
            if has_pentagon(U, x0, W, th):
                th0 = refine_birth(U, x0, W, th - step, th)
                print(f'first pentagon gap at theta = {th0:.4f} deg  (circumference T = {W * 360 / th0:.4f},'
                      f' radius = {W / math.radians(th0):.4f})')
                return
        print('no pentagon in range')


if __name__ == '__main__':
    main()
