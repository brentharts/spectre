#!/usr/bin/env python3
"""
Koch-style "field matching" score for the seam between the ball's pentagon face and the gap.

Koch, Papoutsis-Kiachagias, Giannakoglou (Computers & Fluids 2017, doi:10.1016/j.compfluid.2017.04.001; EUROGEN 2017)
fit a parametric curve/surface to an interface Gamma by minimising the mismatch of two signed-distance fields,

    J_FM = 1/2  integral H2(phi_N) (phi_N - phi_Tar)^2 dOmega,

phi_Tar from the target interface, phi_N from the parametric curve, H2 = 1 in a narrow band around the curve
(here a hard band |phi_N| <= d_NB; Koch uses a smooth band) and 0 elsewhere.  Here the target interface is the
pentagon gap (outline of the union of tiles) and the "curve" is the outline of the ball's pentagon face after each
attachment of spectre_ball_glue.py, both seen in the unrolled plane of the cylinder.  Sign: negative inside the
polygon (the "solid"), positive outside, as in Koch.

    python3 ball_field_matching.py [--theta 433.2] [--band 0.25] [--out ball_cylinder_figs]
"""
import os, sys, math, json, argparse
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors as mc
from shapely.geometry import Polygon, Point
import spectre_ball_glue as bg


def to_planar(g, W3):
    """world points on/near the cylinder -> unrolled (x, y); x = x_gap + R * dphi"""
    phi = np.arctan2(W3[:, 1], W3[:, 0])
    dphi = np.arctan2(np.sin(phi - g.phic), np.cos(phi - g.phic))
    return np.c_[g.g2[0] + g.R * dphi, W3[:, 2]]


def signed_distance(poly, X, Y):
    """phi < 0 inside, > 0 outside (vectorised via shapely 2)"""
    import shapely
    pts = shapely.points(X.ravel(), Y.ravel())
    d = shapely.distance(poly.exterior, pts)
    inside = shapely.contains(poly, pts)
    return np.where(inside, -d, d).reshape(X.shape)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--theta', type=float, default=433.2)
    ap.add_argument('--band', type=float, default=0.25, help='narrow-band half width d_NB (tile edge = 1)')
    ap.add_argument('--out', default='ball_cylinder_figs')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    g = bg.Glue(theta=args.theta)
    target = Polygon(g.corners2)                                    # unrolled coordinates, the gap
    xs = np.linspace(g.g2[0] - 2.0, g.g2[0] + 2.0, 321)
    ys = np.linspace(g.g2[1] - 2.0, g.g2[1] + 2.0, 321)
    X, Y = np.meshgrid(xs, ys)
    dA = (xs[1] - xs[0]) * (ys[1] - ys[0])
    phi_t = signed_distance(target, X, Y)

    res, fields = {}, {}
    for mode in ('rigid', 'global', 'local'):
        P3 = g.deform(g.A, mode)                                    # the face's 5 corners after the attachment
        Q = to_planar(g, P3)
        poly = Polygon(Q[np.argsort(np.arctan2(Q[:, 1] - Q[:, 1].mean(), Q[:, 0] - Q[:, 0].mean()))])
        phi_n = signed_distance(poly, X, Y)
        H2 = (np.abs(phi_n) <= args.band).astype(float)
        J = 0.5 * np.sum(H2 * (phi_n - phi_t) ** 2) * dA
        res[mode] = {'J_FM': float(J),
                     'hausdorff': float(poly.hausdorff_distance(target)),
                     'sym_diff_area': float(poly.symmetric_difference(target).area)}
        fields[mode] = (phi_n - phi_t, H2)
    res['band'] = args.band
    res['target_area'] = float(target.area)
    with open(os.path.join(args.out, 'field_matching.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))

    fig, axs = plt.subplots(1, 4, figsize=(20, 5))
    cs = axs[0].contourf(X, Y, phi_t, levels=np.linspace(-1, 1, 41), cmap='RdBu_r', extend='both')
    axs[0].contour(X, Y, phi_t, levels=[0], colors='k')
    axs[0].set_title('target: signed distance of the gap (phi<0 inside)')
    plt.colorbar(cs, ax=axs[0], shrink=0.8)
    for ax, mode in zip(axs[1:], ('rigid', 'global', 'local')):
        d, H2 = fields[mode]
        cs = ax.contourf(X, Y, np.where(H2 > 0, d, np.nan), levels=np.linspace(-0.2, 0.2, 41), cmap='PuOr', extend='both')
        ax.contour(X, Y, phi_t, levels=[0], colors='k', linewidths=1.2)
        ax.set_title(f"{mode}: phi_N - phi_Tar in the band\nJ_FM = {res[mode]['J_FM']:.2e}, Hausdorff = {res[mode]['hausdorff']:.3f}")
        plt.colorbar(cs, ax=ax, shrink=0.8)
    for ax in axs:
        ax.set_aspect('equal'); ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(ys[0], ys[-1])
    fig.suptitle('Field matching (Koch et al.) between the ball face outline and the gap', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'field_matching.png'), dpi=100)
    print('wrote', os.path.join(args.out, 'field_matching.png'))


if __name__ == '__main__':
    main()
