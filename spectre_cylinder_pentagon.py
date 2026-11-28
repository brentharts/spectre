#!/usr/bin/env python3
"""
3D cylinder figure: the spectre patch wrapped to the angle where the first pentagon
gap appears (see spectre_tiles_cylinder.py), with a pentagon face of the Hat Trick
ball attached in that gap.

Three panels:
  1. the Hat Trick ball (hexasphere) looking at the pentagon that is borrowed
  2. the whole cylinder, facing the pentagon (top layer drawn over the lower one)
  3. close-up: the ball's pentagon fitted into the gap

How the pentagon is attached: the ball's pentagon is a spherical pentagon (5 corners,
cap of a sphere).  Its 5 corners are sent to the 5 corners of the gap and its centre to the
gap centroid; each of the 5 fan triangles (centre, corner i, corner i+1) is mapped
affinely onto the matching triangle of the gap.  The height above the cylinder is the
sphere height of the ball point, scaled by rho so that the ball's pentagon side equals the
mean side of the gap (rho = mean gap side / ball side on the unit sphere); --bulge multiplies
that height (default 1 = true size; the real cap is very shallow).

    python3 spectre_cylinder_pentagon.py [--theta 433.2] [--bulge 1] [--out fig.png]

Needs numpy, scipy, shapely, matplotlib, and the sibling clone of
https://github.com/brentharts/hexasphere (override with $HEXASPHERE).
"""
import os, sys, math, argparse
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
import spectre_tiles_cylinder as cyl

_hex = os.environ.get('HEXASPHERE', os.path.join(_here, '..', 'hexasphere'))
sys.path.insert(0, os.path.join(_hex, 'src'))
from hexasphere.hattrick import HatBall
from hexasphere.hattrick import plot as htplot


def gap_pentagon(tiles, theta):
    x0, x1, y0, y1 = cyl.patch_extent(tiles)
    W = x1 - x0
    U = cyl.patch_union(tiles)
    T, res = cyl.holes_at(U, x0, W, theta)
    pents = [h for a, c, h in res if c == 5 and a > 0.05]
    if not pents:
        sys.exit(f'no pentagon gap at theta={theta}; try --theta 433.2')
    h = pents[0]
    from shapely.geometry import polygon
    h = polygon.orient(h, 1.0)                                  # counter-clockwise
    corners = np.array(h.simplify(1e-3).exterior.coords)[:-1]
    return corners, h, x0, W, T


def ball_pentagon(index=0):
    ball = HatBall.from_frequency(3)
    ball.relax()
    p = ball.pent[index]
    Q = ball.polygon(ball.pentagon_loop(p))
    A = Q[0::2]                                                 # the 5 true corners
    c = A.mean(0); c /= np.linalg.norm(c)
    if np.cross(A[0] - c, A[1] - c) @ c < 0:                    # make counter-clockwise from outside
        A = A[::-1]
    return ball, p, A, c


def lift_cap(corners2d, A, c, bulge=1.0, n=10):
    """-> list of (3 planar points, 3 heights) triangles filling the gap with the ball's cap"""
    g = np.array(corners2d).mean(0)
    sides = np.linalg.norm(corners2d - np.roll(corners2d, -1, 0), axis=1)
    ball_side = np.mean(np.linalg.norm(A - np.roll(A, -1, 0), axis=1))
    rho = sides.mean() / ball_side
    hc = A[0] @ c
    def pt(i, s, t):
        j = (i + 1) % 5
        w = 1 - s - t
        B = w * c + s * A[i] + t * A[j]
        B /= np.linalg.norm(B)
        return w * g + s * corners2d[i] + t * corners2d[j], bulge * rho * (B @ c - hc)
    tris = []
    for i in range(5):
        for a in range(n):
            for b in range(n - a):
                cells = [[(a, b), (a + 1, b), (a, b + 1)]]
                if a + b <= n - 2:
                    cells.append([(a + 1, b), (a + 1, b + 1), (a, b + 1)])
                for cell in cells:
                    P, H = zip(*[pt(i, s_ / n, t_ / n) for s_, t_ in cell])
                    tris.append((np.array(P), np.array(H)))
    return tris, rho


def to3d(xy, h, x0, W, theta, radial=0.0):
    """planar (x,y) of the unrolled patch -> point on the cylinder, lifted by h along the outward normal"""
    th = math.radians(theta)
    R = W / th
    xy = np.atleast_2d(xy)
    phi = th * (xy[:, 0] - x0) / W
    r = R + radial + np.asarray(h)
    return np.c_[r * np.cos(phi), r * np.sin(phi), xy[:, 1]], phi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--theta', type=float, default=433.2)
    ap.add_argument('-k', '--iterations', type=int, default=3)
    ap.add_argument('--bulge', type=float, default=1.0)
    ap.add_argument('--out', default='spectre_cylinder_pentagon.png')
    args = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    tiles = cyl.build_patch(args.iterations)
    corners, hole, x0, W, T = gap_pentagon(tiles, args.theta)
    ball, p, A, c = ball_pentagon()
    tris, rho = lift_cap(corners, A, c, args.bulge)
    th = args.theta
    R = W / math.radians(th)

    cen3, phic = to3d(np.array([hole.centroid.x, hole.centroid.y]), 0, x0, W, th)
    cen3 = cen3[0]; phic = float(phic[0])
    az = math.degrees(phic)
    sides = np.linalg.norm(corners - np.roll(corners, -1, 0), axis=1)
    print(f'gap pentagon: area {hole.area:.4f}, sides {np.round(sides, 3)}, rho {rho:.3f}')

    fig = plt.figure(figsize=(21, 8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 0.7, 1])

    # 1. the ball
    ax1 = fig.add_subplot(gs[0])
    htplot.draw_ball(ax1, ball, c, colour='patch', highlight=p)
    ax1.set_title('Hat Trick ball: the pentagon face we borrow')

    # tiles of the cylinder, layered by wrap number, near side only
    def draw_cyl(ax, rad, layers_eps=0.04, cull=math.pi / 2, face=(1, 1, 1, 0.55), lw=0.4, near=None):
        polys, cols = [], []
        for _, P in tiles:
            cx = P[:, 0].mean()
            layer = int(math.floor((cx - x0) / T))
            Q, ph = to3d(P, 0, x0, W, th, radial=layers_eps * layer)
            m = ph.mean()
            if math.cos(m - phic) < math.cos(cull): continue
            if near is not None and np.linalg.norm(Q.mean(0) - near) > rad: continue
            Qd, _ = to3d(np.vstack([P[i] + (P[(i + 1) % len(P)] - P[i]) * t for i in range(len(P)) for t in (0, .5)]),
                         0, x0, W, th, radial=layers_eps * layer)
            polys.append(Qd)
            cols.append((0.75, 0.82, 0.95, 0.9) if layer == 0 else (0.98, 0.85, 0.7, 0.9))
        ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=(0.1, 0.1, 0.3, 0.8), linewidths=lw))

    def draw_cap(ax):
        polys = []
        for P2, H in tris:
            Q, _ = to3d(P2, H, x0, W, th, radial=0.001)
            polys.append(Q)
        ax.add_collection3d(Poly3DCollection(polys, facecolors=(0.17, 0.17, 0.17, 1), edgecolors=(0.3, 0.3, 0.3, 1),
                                             linewidths=0.2))

    # 2. overview
    ax2 = fig.add_subplot(gs[1], projection='3d')
    draw_cyl(ax2, None)
    draw_cap(ax2)
    ring = cen3 * np.array([1 + 4 / R, 1 + 4 / R, 1])
    ax2.scatter(*ring, s=600, depthshade=False, facecolors='none', edgecolors='red', linewidths=2)
    ax2.set_xlim(-R, R); ax2.set_ylim(-R, R); ax2.set_zlim(-85, 30)
    ax2.set_box_aspect((2 * R, 2 * R, 120), zoom=1.35)
    ax2.view_init(elev=8, azim=az)
    ax2.set_title(f'cylinder  {th:g}° wrap, R={R:.2f}  (red ring = pentagon)')
    ax2.set_axis_off()

    # 3. close-up
    ax3 = fig.add_subplot(gs[2], projection='3d')
    rad = 5.0
    draw_cyl(ax3, rad, lw=0.8, near=cen3)
    draw_cap(ax3)
    ax3.set_xlim(cen3[0] - rad, cen3[0] + rad); ax3.set_ylim(cen3[1] - rad, cen3[1] + rad)
    ax3.set_zlim(cen3[2] - rad, cen3[2] + rad)
    ax3.set_box_aspect((1, 1, 1))
    ax3.view_init(elev=10, azim=az)
    ax3.set_axis_off()
    ax3.set_title(f'close-up: ball pentagon in the gap (bulge x{args.bulge:g})')

    fig.tight_layout()
    fig.savefig(args.out, dpi=100)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
