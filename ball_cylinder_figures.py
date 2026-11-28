#!/usr/bin/env python3
"""
Figures + numbers for SPECTRE_BALL_CYLINDER.md  (ball glued into the skewed pentagon gap).

    python3 ball_cylinder_figures.py [--theta 433.2] [--falloff 50] [--out ball_cylinder_figs]

writes into --out:
    glue_3d.png      the glued object: two 3D views (oblique, side)
    glue_compare.png rigid / global / local attachment: strain heat maps on the ball
    glue_flow.png    displacement flow of the bend, ball height field over the surface, ball -> surface arrows
    metrics.json     every number quoted in the markdown
"""
import os, sys, math, json, argparse
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors as mc
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import spectre_tiles_cylinder as cyl
import spectre_cylinder_pentagon as scp
import spectre_ball_glue as bg
from hexasphere.hattrick import plot as htplot

PALETTE = htplot.PALETTE
LIGHT = np.array([0.35, 0.55, 1.0]); LIGHT = LIGHT / np.linalg.norm(LIGHT)


def shade(tris3, base_rgb, light):
    n = np.cross(tris3[:, 1] - tris3[:, 0], tris3[:, 2] - tris3[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    sh = 0.5 + 0.5 * np.abs(n @ light)
    return np.clip(base_rgb * sh[:, None], 0, 1)


def base_colours(info):
    out = np.zeros((len(info), 3))
    for i, v in enumerate(info):
        if v == -2: out[i] = mc.to_rgb('#222222')
        elif v == -1: out[i] = mc.to_rgb('#777777')
        else: out[i] = mc.to_rgb(PALETTE[v % 4])
    return out


def cylinder_tiles_near(g, radius):
    """wrapped tile outlines (densified) within `radius` of the glue point, with layer index"""
    polys, layers = [], []
    for _, P in g.tiles:
        layer = int(math.floor((P[:, 0].mean() - g.x0) / g.T))
        dense = np.vstack([P[i] + (P[(i + 1) % len(P)] - P[i]) * t for i in range(len(P)) for t in (0, .5)])
        Q, _ = scp.to3d(dense, 0, g.x0, g.W, g.theta, radial=0.04 * layer)
        if np.linalg.norm(Q.mean(0) - g.g3) < radius:
            polys.append(Q); layers.append(layer)
    return polys, layers


# ------------------------------------------------------------------ figure A ----
def fig_glue3d(g, tris, info, loc, out):
    polys, layers = cylinder_tiles_near(g, 16)
    tcol = [(0.75, 0.82, 0.95, 1) if l == 0 else (0.98, 0.85, 0.7, 1) for l in layers]
    bcol = np.c_[shade(loc, base_colours(info), LIGHT), np.ones(len(loc))]
    fig = plt.figure(figsize=(18, 8.5))
    for k, (dae, el, title) in enumerate([(30, 28, 'oblique view'), (100, 3, 'side view: ball resting on the cylinder')]):
        ax = fig.add_subplot(1, 2, k + 1, projection='3d')
        col = Poly3DCollection(list(loc) + polys, facecolors=list(bcol) + tcol, edgecolors='none')
        col.set_edgecolor([(0, 0, 0, 0)] * len(loc) + [(0.1, 0.1, 0.3, 0.8)] * len(polys))
        ax.add_collection3d(col)
        seam = np.vstack([g.Tcorner, g.Tcorner[:1]])
        ax.plot(*seam.T, color='red', lw=2.5, zorder=10)
        c0 = g.g3 + g.sgn * g.n * g.rho * 0.6
        r = 8.5
        ax.set_xlim(c0[0] - r, c0[0] + r); ax.set_ylim(c0[1] - r, c0[1] + r); ax.set_zlim(c0[2] - r, c0[2] + r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=el, azim=math.degrees(g.phic) + dae)
        ax.set_axis_off(); ax.set_title(title)
    fig.suptitle(f'Hat Trick ball glued into the pentagon gap  (theta={g.theta:g} deg, local bend, '
                 f'falloff {math.degrees(g.falloff):.0f} deg)', fontsize=13)
    fig.tight_layout(); fig.savefig(out, dpi=100); plt.close(fig)


# ------------------------------------------------------------------ figure B ----
def azimuthal(g, tris):
    """map ball triangles (unit vectors) to the plane (gamma cos a, gamma sin a), gamma = angle from face axis (deg)"""
    cen = tris.mean(1)
    cen /= np.linalg.norm(cen, axis=1, keepdims=True)
    P = tris.reshape(-1, 3)
    p2, f3 = g.planar(P)
    gam = np.degrees(np.arccos(np.clip(f3, -1, 1)))
    az = np.arctan2(p2[:, 1], p2[:, 0])
    xy = np.stack([gam * np.cos(az), gam * np.sin(az)], 1).reshape(-1, 3, 2)
    return xy, gam.reshape(-1, 3)


def fig_compare(g, tris, info, defs, out, metrics):
    rig = defs['rigid']
    xy, gam = azimuthal(g, tris)
    front = gam.max(1) < 75
    a2, _ = g.planar(g.A)
    gA = np.degrees(np.arccos(np.clip(g.A @ g.c, -1, 1)))
    azA = np.arctan2(a2[:, 1], a2[:, 0])
    face = np.stack([gA * np.cos(azA), gA * np.sin(azA)], 1)
    fig, axs = plt.subplots(2, 3, figsize=(17, 11))
    for j, mode in enumerate(['rigid', 'global', 'local']):
        sv = bg.strain_between(rig, defs[mode])
        la = np.log(sv[:, 0] * sv[:, 1]); an = np.log(sv[:, 0] / sv[:, 1])
        resid = {'rigid': metrics['rigid_corner_residual'], 'global': metrics['global_corner_residual'],
                 'local': metrics['local_corner_residual']}[mode]
        for i, (val, cmap, norm, lab) in enumerate([
                (la, 'RdBu_r', mc.TwoSlopeNorm(0, -0.5, 0.5), 'log area strain  ln(s1 s2)'),
                (an, 'magma_r', mc.Normalize(0, 0.8), 'shear  ln(s1 / s2)')]):
            ax = axs[i, j]
            pc = PolyCollection(xy[front], array=val[front], cmap=cmap, norm=norm, edgecolors='none')
            ax.add_collection(pc)
            ax.fill(*np.vstack([face, face[:1]]).T, facecolor='none', edgecolor='k', lw=1.5)
            ax.set_xlim(-75, 75); ax.set_ylim(-75, 75); ax.set_aspect('equal')
            for rr in (30, 60): ax.add_patch(plt.Circle((0, 0), rr, fill=False, ls=':', color='gray', lw=0.7))
            if i == 0:
                ax.set_title(f'{mode}\nmax corner miss {max(resid):.3f} (side = {g.gap_sides.mean():.2f})\n'
                             f'area strain {np.exp(la).min():.2f}..{np.exp(la).max():.2f}')
            else:
                ax.set_title(f'max shear s1/s2 = {np.exp(an).max():.2f}')
            plt.colorbar(pc, ax=ax, shrink=0.75, label=lab)
            ax.set_xlabel('angle from the pentagon axis (deg), azimuthal map of the near hemisphere')
    fig.suptitle('Attaching the ball: strain relative to the rigid, undeformed ball', fontsize=14)
    fig.tight_layout(); fig.savefig(out, dpi=100); plt.close(fig)


# ------------------------------------------------------------------ figure C ----
def fig_flow(g, tris, info, rig, loc, out):
    fig = plt.figure(figsize=(21, 7.5))
    # ---- (a) in-plane displacement flow of the local bend (tangent plane, unrolled coordinates)
    ax = fig.add_subplot(1, 3, 1)
    cen_r = rig.mean(1); cen_l = loc.mean(1)
    d = cen_l - cen_r
    dx = d @ g.ex; dy = d @ g.ey
    x = g.g2[0] + (cen_r - g.g3) @ g.ex; y = g.g2[1] + (cen_r - g.g3) @ g.ey
    sel = (np.array([(t @ g.n) for t in (cen_r - g.ctr)]) * g.sgn * (-1) > -0.5) & (np.hypot(x - g.g2[0], y - g.g2[1]) < 4.2)
    # near hemisphere only: facing the surface
    f3 = (tris.mean(1) @ g.c)
    sel &= f3 > 0.2
    mag = np.hypot(dx, dy)
    tiles_xy = [(P) for _, P in g.tiles]
    for i in range(-1, int(math.ceil(g.theta / 360)) + 1):
        ax.add_collection(PolyCollection([P + [i * g.T, 0] for P in tiles_xy],
                                         facecolors=[(0.9, 0.9, 0.95, 0.5)] * len(tiles_xy), edgecolors=(0.3, 0.3, 0.5, 0.7), lw=0.6))
    ax.fill(*np.vstack([g.corners2, g.corners2[:1]]).T, color='red', alpha=0.25)
    ax.plot(*np.vstack([g.corners2, g.corners2[:1]]).T, color='red', lw=1.5)
    q = ax.quiver(x[sel], y[sel], dx[sel] * 6, dy[sel] * 6, mag[sel], cmap='viridis', angles='xy', scale_units='xy', scale=1, width=0.003)
    plt.colorbar(q, ax=ax, shrink=0.7, label='|in-plane displacement| (tile edge = 1)')
    ax.set_xlim(g.g2[0] - 4.2, g.g2[0] + 4.2); ax.set_ylim(g.g2[1] - 4.2, g.g2[1] + 4.2); ax.set_aspect('equal')
    ax.set_title('flow of the bend: rigid ball -> glued ball\n(arrows x6, ball seen from the surface; red = gap)')

    # ---- (b) height field of the ball over the surface (unrolled coords), slope arrows
    ax = fig.add_subplot(1, 3, 2)
    V = loc.reshape(-1, 3)
    phi = np.arctan2(V[:, 1], V[:, 0]); dphi = np.arctan2(np.sin(phi - g.phic), np.cos(phi - g.phic))
    X = g.g2[0] + g.R * dphi; Y = V[:, 2]; H = np.hypot(V[:, 0], V[:, 1]) - g.R
    fr = (tris.reshape(-1, 3) @ g.c).reshape(-1, 3).min(1) > 0.0      # under-side (surface facing) triangles
    Xt, Yt, Ht = X.reshape(-1, 3), Y.reshape(-1, 3), H.reshape(-1, 3)
    import matplotlib.tri as mtri
    tri = mtri.Triangulation(Xt[fr].ravel(), Yt[fr].ravel(), np.arange(fr.sum() * 3).reshape(-1, 3))
    cs = ax.tricontourf(tri, Ht[fr].ravel(), levels=24, cmap='cividis')
    plt.colorbar(cs, ax=ax, shrink=0.7, label='height of the ball above the surface (units of tile edge)')
    # slope arrows on a regular grid (downhill direction, length capped)
    from scipy.interpolate import griddata
    pts_ = np.c_[Xt[fr].ravel(), Yt[fr].ravel()]; val_ = Ht[fr].ravel()
    interp = lambda xx, yy: griddata(pts_, val_, (xx, yy), method='linear')
    gxs = np.linspace(g.g2[0] - 3.2, g.g2[0] + 3.2, 17); gys = np.linspace(g.g2[1] - 3.6, g.g2[1] + 3.6, 19)
    GX, GY = np.meshgrid(gxs, gys)
    h0 = interp(GX, GY)
    e = 0.05
    hx = (interp(GX + e, GY) - interp(GX - e, GY)) / (2 * e)
    hy = (interp(GX, GY + e) - interp(GX, GY - e)) / (2 * e)
    gm = np.hypot(hx, hy)
    ok = np.isfinite(gm) & (gm > 1e-3) & (h0 < 2.6)
    L = np.minimum(gm, 1.5) / np.maximum(gm, 1e-9) * 0.35
    ax.quiver(GX[ok], GY[ok], (-hx * L)[ok], (-hy * L)[ok], color='w', angles='xy', scale_units='xy', scale=1, width=0.004)
    for i in range(-1, int(math.ceil(g.theta / 360)) + 1):
        ax.add_collection(PolyCollection([P + [i * g.T, 0] for P in tiles_xy], facecolors='none', edgecolors=(0, 0, 0, 0.45), lw=0.5))
    ax.plot(*np.vstack([g.corners2, g.corners2[:1]]).T, color='red', lw=1.8)
    ax.set_xlim(g.g2[0] - 4.2, g.g2[0] + 4.2); ax.set_ylim(g.g2[1] - 4.2, g.g2[1] + 4.2); ax.set_aspect('equal')
    ax.set_title('the ball seen from the surface: height heat map\nwhite arrows = downhill direction (length ~ slope, capped)\nfootprint is the radial shadow of the ball on the cylinder')

    # ---- (c) 3D: arrows from the ball's under-side down to their feet on the cylinder
    ax3 = fig.add_subplot(1, 3, 3, projection='3d')
    ptsA, layA = cylinder_tiles_near(g, 9)
    ax3.add_collection3d(Poly3DCollection(ptsA, facecolors=[(0.75, 0.82, 0.95, 0.55) if l == 0 else (0.98, 0.85, 0.7, 0.55) for l in layA],
                                          edgecolors=(0.1, 0.1, 0.3, 0.5), linewidths=0.4))
    cen = loc.mean(1)
    ghost = Poly3DCollection(list(loc[::3]), facecolors=(0.6, 0.6, 0.6, 0.10), edgecolors='none')
    ax3.add_collection3d(ghost)
    under = (tris.mean(1) @ g.c) > 0.3
    sel = np.where(under)[0][::17]
    P0 = cen[sel]
    rr = np.hypot(P0[:, 0], P0[:, 1])
    foot = P0.copy(); foot[:, 0] *= g.R / rr; foot[:, 1] *= g.R / rr
    hgt = rr - g.R
    nrm = mc.Normalize(hgt.min(), hgt.max())
    ax3.quiver(P0[:, 0], P0[:, 1], P0[:, 2], foot[:, 0] - P0[:, 0], foot[:, 1] - P0[:, 1], foot[:, 2] - P0[:, 2],
               colors=plt.cm.cividis(nrm(hgt)), arrow_length_ratio=0.12, linewidths=1.0)
    ax3.scatter(*P0.T, s=6, c=hgt, cmap='cividis')
    c0 = g.g3 + g.sgn * g.n * g.rho * 0.55
    r = 5.2
    ax3.set_xlim(c0[0] - r, c0[0] + r); ax3.set_ylim(c0[1] - r, c0[1] + r); ax3.set_zlim(c0[2] - r, c0[2] + r)
    ax3.set_box_aspect((1, 1, 1)); ax3.view_init(elev=14, azim=math.degrees(g.phic) + 70); ax3.set_axis_off()
    ax3.set_title("flow from the 3D ball into the 2D surface:\nnearest-point projection of the ball's under-side (colour = height)")
    fig.suptitle('Flows between the ball and the cylinder surface', fontsize=14)
    fig.tight_layout(); fig.savefig(out, dpi=100); plt.close(fig)



# ----------------------------------------------------------------------- main ----
def other_pentagons(tiles):
    """gap pentagons of other angle windows: (theta, angles, sides, area)"""
    x0, x1, _, _ = cyl.patch_extent(tiles); W = x1 - x0
    U = cyl.patch_union(tiles)
    out = []
    for th in (433.2, 436.0, 553.0, 620.0, 635.0, 644.0, 800.0, 830.0, 894.0):
        T, res = cyl.holes_at(U, x0, W, th)
        for a, c, h in res:
            if c == 5 and a > 0.05:
                from shapely.geometry import polygon
                h = polygon.orient(h, 1.0)
                Q = np.array(h.simplify(1e-3).exterior.coords)[:-1]
                out.append({'theta': th, 'area': round(a, 4), 'angles': bg.planar_angles(Q).round(1).tolist(),
                            'sides': np.linalg.norm(Q - np.roll(Q, -1, 0), axis=1).round(3).tolist()})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--theta', type=float, default=433.2)
    ap.add_argument('--falloff', type=float, default=50.0)
    ap.add_argument('--side', default='out', choices=['out', 'in'])
    ap.add_argument('--out', default='ball_cylinder_figs')
    ap.add_argument('--skip-others', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    g = bg.Glue(theta=args.theta, side=args.side, falloff=args.falloff)
    tris, info = bg.ball_mesh(g.ball, g.p)
    defs = {m: g.deform(tris, m) for m in ('rigid', 'global', 'local')}
    metrics = bg.summary(g)
    sv = bg.strain_between(defs['rigid'], defs['local'])
    metrics['local_area_strain_range'] = [float((sv[:, 0] * sv[:, 1]).min()), float((sv[:, 0] * sv[:, 1]).max())]
    metrics['local_max_shear'] = float((sv[:, 0] / sv[:, 1]).max())
    metrics['local_fraction_touched'] = float((np.linalg.norm(defs['local'] - defs['rigid'], axis=2).max(1) > 1e-9).mean())
    svg = bg.strain_between(defs['rigid'], defs['global'])
    metrics['global_area_strain_range'] = [float((svg[:, 0] * svg[:, 1]).min()), float((svg[:, 0] * svg[:, 1]).max())]
    metrics['global_max_shear'] = float((svg[:, 0] / svg[:, 1]).max())
    metrics['global_L'] = np.round(g.L, 4).tolist()
    metrics['falloff_deg'] = args.falloff
    if not args.skip_others:
        metrics['other_gap_pentagons'] = other_pentagons(g.tiles)

    fig_glue3d(g, tris, info, defs['local'], os.path.join(args.out, 'glue_3d.png'))
    fig_compare(g, tris, info, defs, os.path.join(args.out, 'glue_compare.png'), metrics)
    fig_flow(g, tris, info, defs['rigid'], defs['local'], os.path.join(args.out, 'glue_flow.png'))
    with open(os.path.join(args.out, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=1)
    print(json.dumps({k: v for k, v in metrics.items() if k != 'other_gap_pentagons'}, indent=1))
    print('wrote figures to', args.out)


if __name__ == '__main__':
    main()
