"""
compare_biometry_methods.py
Compare three ways of computing the biometries on the same segmentations
(every observer of the inter-observer study, plus the network):

  ellipsenet  frame from the EllipseNet skull ellipse (skull_ellipses.csv),
              measured with fetal_biometry.measure: DTC, CM, PN, CSPV
  hc18_unet   frame from Moritake's HC18-trained UNet + robust_fit_ellipse
              (skull_pipeline.py -> OOO_ellipse_params.csv), measured with the
              same fetal_biometry.measure: DTC, CM, PN, CSPV
  com         Mariano's compute_tcd (biometrics.py): axes of the cerebellum
              through its centre of mass, chosen by minimising the bounding-box
              aspect ratio. Gives the TCD only (compared with DTC).

  consensus   one front-to-back axis per image, used for every observer,
              combined from the two skull ellipses and the centre-of-mass axis
              of the doctors' consensus (STAPLE) cerebellum, after an outlier
              step (--close-deg, default 10):
              all three close -> average all three; two close and the third
              not -> drop the third and average the two; all far apart -> use
              the one closest to the average of the other two. Axes are
              averaged with doubled angles; the line's sideways position is
              the average of the kept methods' points; PN uses the skull
              centre slid onto the line. Logged in consensus_axis.csv.

Because the masks and the measuring code are the same for the two ellipse
methods, any difference between them comes from the skull ellipse alone.

    python compare_biometry_methods.py "Estudi compartiu expertVSnoexpert" \
        --dicom Cerebel_dicom_anonim \
        --ellipsenet skull_ellipses.csv --hc18 OOO_ellipse_params.csv \
        --network StudyPredictions/fcn-resnet50 --out method_comparison

Outputs in --out:
  biometry_long.csv       case, observer, method, measure, value_mm
  method_pairs.csv        per measure and pair of methods: bias, SD, limits of
                          agreement, median/max |difference|, worst cases
  observer_spread.csv     per measure and method: spread between observers
                          (SD across observers within a case), to judge
                          whether method differences matter
  consensus_axis.csv      per image: each method's axis angle, which rule was
                          applied and which methods were kept
  bland_altman_DTC.png    the method pairs for DTC/TCD
Needs segmentation_agreement.py and fetal_biometry.py in the same folder.
"""
import os
import re
import math
import argparse
import itertools

import numpy as np
import pandas as pd

from segmentation_agreement import read_xcf, read_network, staple, roi, NETWORK
from fetal_biometry import Ellipse, measure, read_dicom, ellipse_frame_mm

MEASURES = ['DTC', 'CM', 'PN', 'CSPV']
METHODS = ['ellipsenet', 'hc18_unet', 'com', 'consensus']


def case_id(name):
    name = os.path.basename(str(name).strip())
    name = re.sub(r'^result_', '', name)
    return re.sub(r'\.(xcf|dcm|png)$', '', name, flags=re.IGNORECASE)


def read_ellipses(path):
    """Either format: fetal_biometry (case, x0, y0, a, b, theta) or
    skull_pipeline.py (name, a, b, x0, y0, theta)."""
    df = pd.read_csv(path, encoding='utf-8-sig', dtype={'case': str, 'name': str})
    key = 'case' if 'case' in df else 'name'
    return {case_id(r[key]): Ellipse(float(r['x0']), float(r['y0']), float(r['a']),
                                     float(r['b']), float(r['theta']))
            for _, r in df.iterrows()}


# ------------------------------------------------------------------ Mariano's TCD
# compute_tcd from marianocabezas/fetal-brain biometrics.py. The axis search is
# the same Adam optimisation from the same n_init starting angles, run for all
# starting angles at once (Adam is element-wise, so each angle follows exactly
# the trajectory it would follow alone). Spacing is passed as (sx, sy); the
# original passes PixelSpacing, which is (row, col) = (sy, sx).
def find_cerebellum_axes(x, y, n_init=32, n_iters=1000, lr=5e-2, device=None):
    import torch
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tx = torch.as_tensor(x, dtype=torch.float32, device=device)
    ty = torch.as_tensor(y, dtype=torch.float32, device=device)
    nx, ny = tx - tx.mean(), ty - ty.mean()
    theta = torch.linspace(0, math.pi / 2, n_init + 1)[:-1].to(device).requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=lr)

    def ratios(th):
        c, s = torch.cos(th)[:, None], torch.sin(th)[:, None]
        pu = nx[None] * c + ny[None] * s
        pv = -nx[None] * s + ny[None] * c
        l1 = pu.max(1).values - pu.min(1).values
        l2 = pv.max(1).values - pv.min(1).values
        return torch.minimum(l1, l2) / torch.maximum(l1, l2)

    for _ in range(n_iters):
        opt.zero_grad()
        ratios(theta).sum().backward()
        opt.step()
    with torch.no_grad():
        r = ratios(theta)
        k = int(torch.argmin(r))
        c, s = math.cos(theta[k].item()), math.sin(theta[k].item())
    return np.array([c, s]), np.array([s, -c])


def line_mask_intersections(center, direction, vert_edges, horiz_edges, eps=1e-9):
    cx, cy = center
    dx, dy = direction
    vx, vy_lo, vy_hi = vert_edges
    hy, hx_lo, hx_hi = horiz_edges
    ts, pts = [], []
    if abs(dx) > eps:
        t = (vx - cx) / dx
        y_at = cy + t * dy
        ok = (y_at >= vy_lo - 1e-6) & (y_at <= vy_hi + 1e-6)
        ts.append(t[ok])
        pts.append(np.stack([vx[ok], y_at[ok]], axis=1))
    if abs(dy) > eps:
        t = (hy - cy) / dy
        x_at = cx + t * dx
        ok = (x_at >= hx_lo - 1e-6) & (x_at <= hx_hi + 1e-6)
        ts.append(t[ok])
        pts.append(np.stack([x_at[ok], hy[ok]], axis=1))
    ts = np.concatenate(ts)
    pts = np.concatenate(pts, axis=0)
    pos, neg = ts > eps, ts < -eps
    if not pos.any() or not neg.any():
        return None                      # centre of mass outside the mask on one side
    return pts[neg][np.argmin(ts[neg])], pts[pos][np.argmax(ts[pos])]


def compute_tcd(cerebellum, spacing, n_init=32, n_iters=1000, lr=5e-2, device=None,
                return_axis=False):
    """TCD in mm. With return_axis=True also returns the centre of mass and
    the direction of the long (transverse) axis, both in pixels."""
    y, x = np.where(cerebellum)
    if len(x) < 3:
        return (np.nan, None, None) if return_axis else np.nan
    c = (np.mean(x), np.mean(y))
    v1, v2 = find_cerebellum_axes(x, y, n_init, n_iters, lr, device)
    rows, cols = np.where(cerebellum[:, 1:] != cerebellum[:, :-1])
    vert = (cols + 0.5, rows - 0.5, rows + 0.5)
    rows2, cols2 = np.where(cerebellum[1:, :] != cerebellum[:-1, :])
    horiz = (rows2 + 0.5, cols2 - 0.5, cols2 + 0.5)
    lengths, dirs = [], []
    for v in (v1, v2):
        r = line_mask_intersections(c, v, vert, horiz)
        if r is None:
            continue
        p0, p1 = r
        lengths.append(np.hypot((p1[0] - p0[0]) * spacing[0], (p1[1] - p0[1]) * spacing[1]))
        dirs.append(v)
    if not lengths:
        return (np.nan, None, None) if return_axis else np.nan
    k = int(np.argmax(lengths))
    return (lengths[k], np.array(c), dirs[k]) if return_axis else lengths[k]


# ------------------------------------------------------------------ consensus axis
def axial_diff(a, b):
    """Smallest angle between two axes (radians; axes are modulo 180 deg)."""
    d = (a - b) % np.pi
    return min(d, np.pi - d)


def axial_mean(thetas):
    """Mean of axes, computed with doubled angles."""
    t = np.asarray(thetas)
    return 0.5 * np.arctan2(np.sin(2 * t).mean(), np.cos(2 * t).mean())


def consensus_axis(cands, close_deg=10.0):
    """cands: dict method -> (point_mm, unit_direction_mm, skull_centre_mm or None).
    Outlier step:
      - all pairwise differences <= close_deg   -> combine all three
      - the closest pair is close and the third
        is not close to both of them            -> drop the third, combine the pair
      - no pair is close                        -> keep only the method closest to
                                                   the average of the other two
    Returns (point_mm, u, v, pn_centre_mm, kept, rule, angles_deg)."""
    names = list(cands)
    th = {m: np.arctan2(cands[m][1][1], cands[m][1][0]) for m in names}
    tol = np.deg2rad(close_deg)
    if len(names) == 1:
        kept, rule = names, 'only one method available'
    elif len(names) == 2:
        a, b = names
        if axial_diff(th[a], th[b]) <= tol:
            kept, rule = names, 'two methods, close'
        else:
            kept, rule = names, 'two methods, far apart: averaged (check)'
    else:
        pairs = sorted(itertools.combinations(names, 2),
                       key=lambda q: axial_diff(th[q[0]], th[q[1]]))
        a, b = pairs[0]
        third = [m for m in names if m not in (a, b)][0]
        if axial_diff(th[a], th[b]) <= tol:
            if max(axial_diff(th[third], th[a]), axial_diff(th[third], th[b])) <= tol:
                kept, rule = names, 'all three close'
            else:
                kept, rule = [a, b], 'dropped {}'.format(third)
        else:
            dist = {m: axial_diff(th[m], axial_mean([th[o] for o in names if o != m]))
                    for m in names}
            best = min(dist, key=dist.get)
            kept, rule = [best], 'all far apart: used {}'.format(best)
    t = axial_mean([th[m] for m in kept])
    u = np.array([np.cos(t), np.sin(t)])
    n = np.array([-u[1], u[0]])
    off = np.mean([n @ cands[m][0] for m in kept])       # sideways position of the line
    point = off * n
    centres = ([cands[m][2] for m in kept if cands[m][2] is not None] or
               [cands[m][2] for m in names if cands[m][2] is not None])
    pn = None
    if centres:
        c = np.mean(centres, axis=0)
        pn = c - (n @ c - off) * n                       # skull centre slid onto the line
    return point, u, n, pn, kept, rule, {m: np.rad2deg(th[m]) % 180 for m in names}


def doctors_consensus(masks):
    """STAPLE consensus of the doctors' masks (as in segmentation_agreement)."""
    st = np.stack(masks)
    R = roi(st)
    out = np.zeros(st.shape[1:], bool)
    if R.any():
        W, _, _ = staple(st[:, R])
        out[R] = W >= 0.5
    return out


def list_study(root):
    """Observer folders (those with .xcf files) and the sorted list of cases."""
    observers = sorted(d for d in os.listdir(root)
                       if os.path.isdir(os.path.join(root, d))
                       and any(f.endswith('.xcf') for f in os.listdir(os.path.join(root, d))))
    cases = sorted(set.union(*[{f[:-4] for f in os.listdir(os.path.join(root, o))
                                if f.endswith('.xcf')} for o in observers]))
    return observers, cases


def load_case(root, observers, case, dicom, network=None):
    """Image, pixel spacing and dict observer -> masks for one case (None if no DICOM)."""
    dpath = os.path.join(dicom, case + '.dcm')
    if not os.path.exists(dpath):
        print('MISSING DICOM', case)
        return None, None, None
    image, spacing = read_dicom(dpath)
    ann = {}
    for o in observers:
        xp = os.path.join(root, o, case + '.xcf')
        if os.path.exists(xp):
            ann[o] = read_xcf(xp)
    if network:
        net = read_network(network, case, image.shape[:2])
        if net is not None:
            ann[NETWORK] = net
    for o in list(ann):
        if any(m.shape != image.shape[:2] for m in ann[o].values()):
            print('SIZE MISMATCH', case, o)
            del ann[o]
    return image, spacing, ann


def case_frame(case, ann, spacing, ell, tcd_init=32, tcd_iters=1000, close_deg=10.0):
    """One consensus axis per image, used for every observer: the two skull
    ellipses plus the centre-of-mass axis of the doctors' consensus cerebellum
    (not of each observer's own outline). Returns (frame, log entry) or (None, None)."""
    cands = {}
    for method, ellipses in ell.items():
        if case in ellipses:
            c_mm, u_mm, _ = ellipse_frame_mm(ellipses[case], spacing)
            cands[method] = (c_mm, u_mm, c_mm)
    cer = [m['cerebellum'] for o, m in ann.items() if o != NETWORK and 'cerebellum' in m]
    cons_cer = doctors_consensus(cer) if len(cer) >= 2 else (cer[0] if cer else None)
    if cons_cer is not None and cons_cer.any():
        _, c_px, long_px = compute_tcd(cons_cer, spacing, tcd_init, tcd_iters, return_axis=True)
        if c_px is not None:
            # front-to-back axis = perpendicular (in mm) to the cerebellum's long axis
            l_mm = long_px * np.asarray(spacing)
            l_mm = l_mm / np.linalg.norm(l_mm)
            cands['com'] = (c_px * np.asarray(spacing), np.array([-l_mm[1], l_mm[0]]), None)
    if not cands:
        return None, None
    point, u, v, pn, kept, rule, angles = consensus_axis(cands, close_deg)
    log = dict(case=case, rule=rule, kept='+'.join(kept),
               com_from='consensus of {} doctors'.format(len(cer)),
               consensus_deg=np.rad2deg(np.arctan2(u[1], u[0])) % 180,
               **{'{}_deg'.format(m): a for m, a in angles.items()})
    return (point, u, v, pn), log


def measure_frame(masks, spacing, point, u, v, pn_centre, image=None):
    """Same definitions as fetal_biometry.measure, with an explicit frame (mm)."""
    from fetal_biometry import longest_parallel, longest_on_axis, nuchal_fold, cisterna_magna, width_across_axis, region, Segment
    empty = np.zeros((1, 1), bool)
    get = lambda k: masks.get(k, empty)
    return {
        'DTC':  longest_parallel(get('cerebellum'), spacing, v),
        'CM':   cisterna_magna(get('cisterna_magna'), spacing, point, u, pn_centre, image),
        'PN':   nuchal_fold(get('nuchal_fold'), spacing, point, u, pn_centre),
        'CSPV': width_across_axis(region(get('cavum'), image, spacing), spacing, point, u, v),
    }


# ------------------------------------------------------------------ statistics
def pair_stats(d):
    d = d.dropna()
    if len(d) < 2:
        return dict(n=len(d))
    b, s = d.mean(), d.std(ddof=1)
    return dict(n=len(d), bias=b, sd=s, loa_low=b - 1.96 * s, loa_high=b + 1.96 * s,
                median_abs=d.abs().median(), max_abs=d.abs().max())


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root')
    p.add_argument('--dicom', default='Cerebel_dicom_anonim')
    p.add_argument('--ellipsenet', required=True)
    p.add_argument('--hc18', required=True)
    p.add_argument('--network')
    p.add_argument('--out', default='method_comparison')
    p.add_argument('--cm', choices=['sector', 'axis'], default='sector',
                   help='CM definition: median of the ray cuts within +-sector-deg of the midline (default) or the cut along the midline')
    p.add_argument('--sector-deg', type=float, default=10.0, help='half-angle of the sector of rays around the midline (degrees)')
    p.add_argument('--pn', choices=['sector', 'midline', 'median', 'longest'], default='sector',
                   help='PN definition: median of the ray cuts within +-sector-deg of the midline (default); midline, median or longest (earlier)')
    p.add_argument('--region', choices=['interior', 'mask'], default='interior',
                   help='CSPV (and CM with --cm axis) on the dark interior of the structure (default) or on the whole outline')
    p.add_argument('--tcd-iters', type=int, default=1000)
    p.add_argument('--tcd-init', type=int, default=32)
    p.add_argument('--close-deg', type=float, default=10.0,
                   help='axes closer than this (degrees) count as agreeing')
    args = p.parse_args()
    import fetal_biometry
    fetal_biometry.PN_MODE = args.pn
    fetal_biometry.CM_MODE = args.cm
    fetal_biometry.SECTOR_DEG = args.sector_deg
    fetal_biometry.REGION = args.region
    os.makedirs(args.out, exist_ok=True)

    ell = {'ellipsenet': read_ellipses(args.ellipsenet), 'hc18_unet': read_ellipses(args.hc18)}
    observers, cases = list_study(args.root)

    rows, cons_log = [], []
    for case in cases:
        image, spacing, ann = load_case(args.root, observers, case, args.dicom, args.network)
        if ann is None:
            continue
        frame, log = case_frame(case, ann, spacing, ell, args.tcd_init, args.tcd_iters, args.close_deg)
        if log is not None:
            cons_log.append(log)

        for o, masks in ann.items():
            for method, ellipses in ell.items():
                if case not in ellipses:
                    continue
                for k, seg in measure(masks, spacing, ellipses[case], image).items():
                    rows.append(dict(case=case, observer=o, method=method, measure=k,
                                     value_mm=seg.length_mm))
            if 'cerebellum' in masks:
                rows.append(dict(case=case, observer=o, method='com', measure='DTC',
                                 value_mm=compute_tcd(masks['cerebellum'], spacing,
                                                      args.tcd_init, args.tcd_iters)))
            if frame is not None:
                for k, seg in measure_frame(masks, spacing, *frame, image=image).items():
                    rows.append(dict(case=case, observer=o, method='consensus', measure=k,
                                     value_mm=seg.length_mm))
        print('done', case, '| missing ellipse:',
              [m for m, e in ell.items() if case not in e] or 'none')

    cl = pd.DataFrame(cons_log)
    cl.to_csv(os.path.join(args.out, 'consensus_axis.csv'), index=False)
    if len(cl):
        print('\nConsensus axis (one per image): rule used')
        print(cl.rule.value_counts().to_string())

    long = pd.DataFrame(rows)
    long.to_csv(os.path.join(args.out, 'biometry_long.csv'), index=False)
    wide = long.pivot_table(index=['case', 'observer', 'measure'], columns='method',
                            values='value_mm').reset_index()

    pair_rows = []
    print('\nMethod A - method B (mm), all observers pooled')
    for m in MEASURES:
        sub = wide[wide.measure == m]
        for a, b in itertools.combinations([x for x in METHODS if x in sub], 2):
            d = (sub[a] - sub[b])
            st = pair_stats(d)
            worst = sub.assign(d=d).dropna(subset=['d']).reindex(d.abs().sort_values(ascending=False).index)[:5]
            st.update(measure=m, method_a=a, method_b=b,
                      worst=', '.join('{}/{} ({:+.2f})'.format(r.case, r.observer, r.d)
                                      for r in worst.itertuples()))
            pair_rows.append(st)
            if st['n'] >= 2:
                print('  {:<5} {:<10} - {:<10} n={:<4d} bias {:+.2f}  SD {:.2f}  LoA [{:.2f}, {:.2f}]  max|d| {:.2f}'.format(
                    m, a, b, st['n'], st['bias'], st['sd'], st['loa_low'], st['loa_high'], st['max_abs']))
    pd.DataFrame(pair_rows).to_csv(os.path.join(args.out, 'method_pairs.csv'), index=False)

    # spread between observers, per method: is a method difference large or small
    # compared with how much the observers differ from each other?
    docs = long[long.observer != NETWORK]
    spread = (docs.groupby(['measure', 'method', 'case']).value_mm.std(ddof=1)
              .groupby(['measure', 'method']).median().rename('median_sd_between_observers')
              .reset_index())
    spread.to_csv(os.path.join(args.out, 'observer_spread.csv'), index=False)
    print('\nSpread between doctors within a case (median SD, mm):')
    print(spread.pivot(index='measure', columns='method', values='median_sd_between_observers')
          .round(2).to_string())

    # Bland-Altman for DTC/TCD
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sub = wide[wide.measure == 'DTC']
    pairs = [(a, b) for a, b in itertools.combinations(METHODS, 2) if a in sub and b in sub]
    if pairs:
        fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 4.2), squeeze=False)
        for ax, (a, b) in zip(axes[0], pairs):
            s = sub[[a, b, 'observer', 'case']].dropna()
            mean, d = (s[a] + s[b]) / 2, s[a] - s[b]
            isnet = s.observer == NETWORK
            ax.scatter(mean[~isnet], d[~isnet], s=14, label='doctors')
            ax.scatter(mean[isnet], d[isnet], s=18, c='tab:red', label='network')
            if len(d) > 1:
                bb, ss = d.mean(), d.std(ddof=1)
                for yv, ls in [(bb, '-'), (bb - 1.96 * ss, '--'), (bb + 1.96 * ss, '--')]:
                    ax.axhline(yv, color='k', ls=ls, lw=0.8)
                ax.set_title('{} - {}\nbias {:+.2f}, LoA [{:.2f}, {:.2f}] mm'.format(
                    a, b, bb, bb - 1.96 * ss, bb + 1.96 * ss), fontsize=10)
            ax.axhline(0, color='grey', lw=0.5)
            ax.set_xlabel('mean DTC (mm)')
            ax.set_ylabel('difference (mm)')
        axes[0][0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, 'bland_altman_DTC.png'), dpi=130)
        plt.close(fig)
    print('\nResults in', args.out)


if __name__ == '__main__':
    main()
