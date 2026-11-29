#!/usr/bin/env python3
"""
Glue a Hat Trick ball onto the skewed pentagon gap of the wrapped spectre patch.

Geometry (see SPECTRE_BALL_CYLINDER.md)
  * the gap is a flat convex pentagon D on the cylinder (angles 120,90,120,90,120 at theta=433.2)
  * the ball's pentagon panel F is a spherical pentagon (120,120,120,120,120), side 2 hat units
  * the ball rests on the OUTSIDE of the cylinder, F plugging the gap (face centre dips slightly
    through the surface).  side='in' puts the ball inside instead.

Three ways to attach (all start from the same rigid placement: a ball of radius rho, rotated and
shifted so F sits on D, with the cyclic labelling/rotation that fits best):
  rigid   -- nothing bends; the corners miss the gap corners (residual reported)
  global  -- the whole ball is squashed by one linear map of the tangent plane (an ellipsoid)
             chosen to fit the 5 corners in least squares; residual remains
  local   -- the displacement of the 5 corners is interpolated over F (piecewise linear on the 5
             fan sectors), extended radially outside F and faded to zero over `falloff` degrees of
             arc, so only the neighbourhood of the seam bends and the corners match exactly.
"""
import os, sys, math
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
import spectre_tiles_cylinder as cyl
import spectre_cylinder_pentagon as scp
sys.path.append( '../hexasphere/src' )
from hexasphere.hattrick import plot as htplot  ## https://github.com/brentharts/hexasphere.git

# ------------------------------------------------------------------ ball mesh ----
def _tri_sub(a, b, c, n):
    """barycentric subdivision of a spherical triangle into n^2 triangles (unit vectors)"""
    def P(i, j):
        w = (n - i - j) / n; s = i / n; t = j / n
        v = w * a + s * b + t * c
        return v / np.linalg.norm(v)
    out = []
    for i in range(n):
        for j in range(n - i):
            out.append([P(i, j), P(i + 1, j), P(i, j + 1)])
            if i + j <= n - 2:
                out.append([P(i + 1, j), P(i + 1, j + 1), P(i, j + 1)])
    return out


def ball_mesh(ball, glue_pent, n_kite=3, n_pent=4):
    """-> tris (N,3,3) unit vectors, info (N,) : hat patch index (>=0), -1 other pentagon, -2 glued pentagon"""
    pc = htplot.patch_colours(ball)
    patch_of_hat = {h: pc[p] for p in ball.pent for h in ball.pentagon_hats(p)}
    tris, info = [], []
    for k in ball.S.kites:
        P = ball.polygon(ball.S.corners(k))
        for quad in htplot._kite_grid(P, n_kite):
            for t in (quad[[0, 1, 2]], quad[[0, 2, 3]]):
                tris.append(t); info.append(patch_of_hat[ball.hat_of[k]])
    for p in ball.pent:
        Q = ball.polygon(ball.pentagon_loop(p))
        c = Q.mean(0); c /= np.linalg.norm(c)
        for i in range(len(Q)):
            for t in _tri_sub(c, Q[i], Q[(i + 1) % len(Q)], n_pent):
                tris.append(np.array(t)); info.append(-2 if p == glue_pent else -1)
    return np.array(tris), np.array(info)


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# ----------------------------------------------------------------- the glue ----
class Glue:
    def __init__(self, theta=433.2, k=3, side='out', falloff=50.0, pent_index=0):
        self.theta = theta
        self.tiles = cyl.build_patch(k)
        corners, hole, x0, W, T = scp.gap_pentagon(self.tiles, theta)
        self.corners2, self.hole, self.x0, self.W, self.T = corners, hole, x0, W, T
        self.R = W / math.radians(theta)
        self.side = side
        self.falloff = math.radians(falloff)
        self.ball, self.p, self.A, self.c = scp.ball_pentagon(pent_index)
        # ---- gap frame on the cylinder
        g2 = np.array([hole.centroid.x, hole.centroid.y])
        self.g2 = g2
        g3, ph = scp.to3d(g2, 0, x0, W, theta)
        self.g3, self.phic = g3[0], float(ph[0])
        ph_ = self.phic
        self.ex = np.array([-math.sin(ph_), math.cos(ph_), 0.0])
        self.ey = np.array([0.0, 0.0, 1.0])
        self.n = np.array([math.cos(ph_), math.sin(ph_), 0.0])
        self.sgn = 1.0 if side == 'out' else -1.0                   # ball body on +n (outside) or -n side
        # ---- ball frame (e1,e2,c)
        c = self.c
        up = np.array([0, 0, 1.0]) if abs(c[2]) < 0.9 else np.array([0, 1.0, 0])
        e1 = np.cross(up, c); e1 /= np.linalg.norm(e1)
        e2 = np.cross(c, e1)
        self.F = np.array([e1, e2, c])
        # ---- scale: ball side on unit sphere -> mean gap side
        sides = np.linalg.norm(corners - np.roll(corners, -1, 0), axis=1)
        self.gap_sides = sides
        Aside = np.mean(np.linalg.norm(self.A - np.roll(self.A, -1, 0), axis=1))
        self.rho = sides.mean() / Aside
        self.hc = float(self.A[0] @ c)                              # height of F's corners (unit sphere)
        # ---- target points on the cylinder
        self.Tcorner = scp.to3d(corners, 0, x0, W, theta)[0]
        self.Tcentre = scp.to3d(g2, self.sgn * self.rho * (self.hc - 1.0), x0, W, theta)[0]
        self._fit_rigid()

    # planar offsets of ball vectors in the world tangent frame, before the psi rotation
    def _planar0(self, P):
        f = P @ self.F.T                                            # (...,3): f1,f2,f3
        return self.rho * np.stack([f[..., 0], -self.sgn * f[..., 1]], -1), f[..., 2]

    def _fit_rigid(self):
        u = self.corners2 - self.g2                                 # gap corners, CCW seen from +n
        a0, _ = self._planar0(self.A)
        best = None
        for rev in (False, True):                                   # labelling direction
            order = np.arange(5)[::-1] if rev else np.arange(5)
            for s in range(5):
                idx = np.roll(order, s)                             # ball corner idx[k] <-> gap corner k
                a = a0[idx]
                # best rotation psi (2D Procrustes, no scale)
                H = a.T @ u
                psi = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
                Rm = np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]])
                res = np.linalg.norm(a @ Rm.T - u, axis=1)
                if best is None or res.sum() < best[0]:
                    best = (res.sum(), psi, idx)
        _, self.psi, self.idx = best
        self.Rpsi = np.array([[math.cos(self.psi), -math.sin(self.psi)], [math.sin(self.psi), math.cos(self.psi)]])
        # ball centre: face centre P=c lands on Tcentre
        self.ctr = self.Tcentre + self.sgn * self.rho * self.n

    def planar(self, P):
        p0, f3 = self._planar0(P)
        return p0 @ self.Rpsi.T, f3

    def rigid(self, P):
        p2, f3 = self.planar(P)
        return self.ctr + p2[..., :1] * self.ex + p2[..., 1:] * self.ey - self.sgn * self.rho * f3[..., None] * self.n

    # ---- corner bookkeeping
    def corner_targets(self):
        """3D targets for the ball's corners A_i (ordered like A)"""
        tgt = np.zeros((5, 3))
        for k in range(5):
            tgt[self.idx[k]] = self.Tcorner[k]
        return tgt

    def corner_disp(self):
        return self.corner_targets() - self.rigid(self.A)

    # ---- deformations (apply to unit vectors P (...,3) -> world points)
    def deform(self, P, mode='local'):
        W0 = self.rigid(P)
        if mode == 'rigid':
            return W0
        if mode == 'global':
            p2, _ = self.planar(P)
            a2, _ = self.planar(self.A)
            tgt = self.corner_targets()
            u = np.stack([(tgt - self.g3) @ self.ex, (tgt - self.g3) @ self.ey], 1)
            L = np.linalg.lstsq(a2, u, rcond=None)[0].T            # 2x2: u ~ L a
            self.L = L
            d = p2 @ (L - np.eye(2)).T
            return W0 + d[..., :1] * self.ex + d[..., 1:] * self.ey
        # local
        shp = P.shape[:-1]
        Pf = P.reshape(-1, 3)
        p2, f3 = self.planar(Pf)
        a2, _ = self.planar(self.A)
        dc = self.corner_disp()
        ang = np.arctan2(a2[:, 1], a2[:, 0])
        order = np.argsort(ang)                                     # corners sorted by azimuth
        a2s, dcs = a2[order], dc[order]
        az = np.arctan2(p2[:, 1], p2[:, 0])
        sec = np.searchsorted(ang[order], az) - 1                   # sector i: between sorted i and i+1
        sec = np.mod(sec, 5)
        i0, i1 = sec, (sec + 1) % 5
        M = np.stack([a2s[i0], a2s[i1]], -1)                         # (N,2,2) columns = sector corners
        s_t = np.linalg.solve(M, p2[..., None])[..., 0]
        s, t = s_t[:, 0], s_t[:, 1]
        kappa = np.maximum(s + t, 1e-12)
        db = (s[:, None] * dcs[i0] + t[:, None] * dcs[i1])          # boundary displacement scaled by kappa
        inside = kappa <= 1.0
        dbnd = db / kappa[:, None]
        gam = np.arccos(np.clip(f3, -1, 1))
        sing_b = np.clip(np.sin(gam) / kappa, 0, 1)
        gam_b = np.arcsin(sing_b)
        w = 1.0 - smoothstep((gam - gam_b) / self.falloff)
        w[gam > math.pi / 2] = 0.0
        disp = np.where(inside[:, None], db, dbnd * w[:, None])
        return (self.rigid(Pf) + disp).reshape(shp + (3,))


# ------------------------------------------------------------------- metrics ----
def strain(tris, deformed):
    """per-triangle singular values (s1>=s2) of the map rigid-triangle -> deformed-triangle"""
    return strain_between(tris, deformed)

def strain_between(A, B):
    EA = np.stack([A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]], -1)       # (N,3,2)
    EB = np.stack([B[:, 1] - B[:, 0], B[:, 2] - B[:, 0]], -1)
    b1 = EA[:, :, 0] / np.linalg.norm(EA[:, :, 0], axis=1, keepdims=True)
    nrm = np.cross(EA[:, :, 0], EA[:, :, 1]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    b2 = np.cross(nrm, b1)
    E2 = np.stack([np.einsum('ni,nic->nc', b1, EA), np.einsum('ni,nic->nc', b2, EA)], 1)   # (N,2,2)
    J = EB @ np.linalg.inv(E2)
    sv = np.linalg.svd(J, compute_uv=False)
    return sv                                                       # (N,2): s1>=s2


def spherical_angles(Q):
    """interior angles (deg) of the spherical polygon with corners Q (unit vectors, CCW)"""
    out = []
    n = len(Q)
    for i in range(n):
        a, b, c = Q[i - 1], Q[i], Q[(i + 1) % n]
        t1 = a - (a @ b) * b; t2 = c - (c @ b) * b
        out.append(math.degrees(math.acos(np.clip(t1 @ t2 / np.linalg.norm(t1) / np.linalg.norm(t2), -1, 1))))
    return np.array(out)


def planar_angles(Q):
    """interior angles (deg) of the planar polygon Q, corners in counter-clockwise order (reflex angles > 180 allowed)"""
    out = []
    n = len(Q)
    for i in range(n):
        a, b = Q[i - 1] - Q[i], Q[(i + 1) % n] - Q[i]
        ang = math.degrees(math.atan2(b[0] * a[1] - b[1] * a[0], a @ b))   # CCW angle from the next edge to the previous one
        out.append(ang % 360.0)
    return np.array(out)


def summary(g):
    """numbers used in SPECTRE_BALL_CYLINDER.md"""
    out = {'theta': g.theta, 'R': g.R, 'T': g.T, 'W': g.W, 'rho': g.rho}
    out['gap_angles'] = planar_angles(g.corners2).round(2).tolist()
    out['gap_sides'] = g.gap_sides.round(4).tolist()
    out['gap_area'] = g.hole.area
    out['ball_face_angles'] = spherical_angles(g.A).round(2).tolist()
    loop = g.ball.polygon(g.ball.pentagon_loop(g.p))
    out['ball_face_area_flat_units'] = float(g.ball.spherical_area(loop) * g.rho ** 2)
    out['ball_face_side_units'] = float(np.mean(np.linalg.norm(g.A - np.roll(g.A, -1, 0), axis=1)) * g.rho)
    rig = g.rigid(g.A)
    out['rigid_corner_residual'] = np.linalg.norm(g.corner_targets() - rig, axis=1).round(4).tolist()
    _ = g.deform(g.A, 'global')
    gl = g.deform(g.A, 'global')
    out['global_corner_residual'] = np.linalg.norm(g.corner_targets() - gl, axis=1).round(4).tolist()
    lo = g.deform(g.A, 'local')
    out['local_corner_residual'] = np.linalg.norm(g.corner_targets() - lo, axis=1).round(6).tolist()
    return out


if __name__ == '__main__':
    import json
    g = Glue()
    print(json.dumps(summary(g), indent=1))
