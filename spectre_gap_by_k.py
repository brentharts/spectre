#!/usr/bin/env python3
"""
Which pentagonal gaps does the wrapped patch have, and how does that depend on the patch order k?

For k = 2..5 sweep the total wrap angle theta, and at every angle where an enclosed gap with five corners (area > 0.05)
exists but did not at the previous angle, record its area, true interior angles (reflex corners > 180 included) and sides.
The first `--windows` windows per k are written to ball_cylinder_figs/gap_by_k.json.

    python3 spectre_gap_by_k.py [--k 2 3 4 5] [--lo 300 --hi 700] [--windows 8]

Result recorded in SPECTRE_BALL_CYLINDER.md section 6 and in the qwla roadmap, Stage 11.
"""
import os, sys, json, argparse, math
import numpy as np
_here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _here)
import spectre_tiles_cylinder as cyl
import spectre_ball_glue as bg
from shapely.geometry import polygon


def pentagons(U, x0, W, th):
    T, res = cyl.holes_at(U, x0, W, th)
    out = []
    for a, n, h in res:
        if n == 5 and a > 0.05:
            h = polygon.orient(h, 1.0)
            Q = np.array(h.simplify(1e-3).exterior.coords)[:-1]
            ang = bg.planar_angles(Q)
            out.append({'area': round(float(a), 4), 'angles': [int(round(x)) for x in ang],
                        'sides': [round(float(s), 3) for s in np.linalg.norm(Q - np.roll(Q, -1, 0), axis=1)],
                        'convex': bool(ang.max() < 179.5)})
    return out


def canon(p):
    """the cyclic angle pattern, up to rotation and reversal: one key per kind of gap"""
    a = p['angles']; n = len(a)
    rots = [tuple(a[i:] + a[:i]) for i in range(n)]
    b = a[::-1]
    rots += [tuple(b[i:] + b[:i]) for i in range(n)]
    return min(rots)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--k', type=int, nargs='+', default=[2, 3, 4, 5])
    ap.add_argument('--lo', type=float, default=300); ap.add_argument('--hi', type=float, default=700)
    ap.add_argument('--windows', type=int, default=8)
    ap.add_argument('--out', default=os.path.join(_here, 'ball_cylinder_figs', 'gap_by_k.json'))
    args = ap.parse_args()
    result = {}
    for k in args.k:
        tiles = cyl.build_patch(k)
        x0, x1, _, _ = cyl.patch_extent(tiles); W = x1 - x0
        U = cyl.patch_union(tiles)
        step = 0.25 if k <= 4 else 0.5
        prev = set(); wins = []
        for th in np.arange(args.lo, args.hi, step):
            cur = pentagons(U, x0, W, th)
            keys = set()
            for p in cur:
                key = canon(p)
                if key in keys: continue                        # point-symmetric copy of a gap already listed
                keys.add(key)
                if key not in prev:
                    wins.append({'theta': round(float(th), 3), **p})
            prev = keys
            if len(wins) >= args.windows: break
        if wins and not any(pentagons(U, x0, W, wins[0]['theta'] - step)):
            lo, hi = wins[0]['theta'] - step, wins[0]['theta']
            t0 = float(cyl.refine_birth(U, x0, W, lo, hi, iters=24))
            hit = [p for p in pentagons(U, x0, W, t0 + 1e-4) if canon(p) == canon(wins[0])]
            if hit: wins[0] = {'theta': round(t0, 4), **hit[0]}
        result[str(k)] = {'tiles': len(tiles), 'W': round(float(W), 3), 'step': step, 'windows': wins}
        print(f'k={k}: {len(tiles)} tiles, W={W:.2f}')
        for w in wins:
            print(f"   theta {w['theta']:8.3f}  area {w['area']:.3f}  angles {w['angles']}  sides {w['sides']}  {'convex' if w['convex'] else 'reflex'}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=1)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
