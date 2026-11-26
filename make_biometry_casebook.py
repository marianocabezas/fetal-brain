"""
make_biometry_casebook.py
PDF with one page per case showing where the automatic biometries are measured:
one panel per doctor (on her annotation) and one for the network (on its
segmentation), each with the outline, the skull axis and the five measurement
lines, and under it the automatic values with the doctor's hand measurement
in brackets. Meant for the doctors to check the measurements by eye.

    python make_biometry_casebook.py "Estudi compartiu expertVSnoexpert" \
        --dicom Cerebel_dicom_anonim --network StudyPredictions/fcn-resnet50 \
        --ellipsenet skull_ellipses.csv --hc18 OOO_ellipse_params.csv \
        --hand hand_measurements.csv --out biometry_casebook.pdf

The frame and the measurements are those of compare_biometry_methods.py
(consensus skull axis), and the annotations are read as in
segmentation_agreement.py.
"""
import argparse

import numpy as np
import pandas as pd

from segmentation_agreement import STRUCTURES, NETWORK
from compare_biometry_methods import read_ellipses, list_study, load_case, case_frame, measure_frame
from make_casebook import gray, shrink as img_shrink, COLOURS as STRUCT_COLOURS

MEASURES = ['DTC', 'CM', 'PN', 'CSPV']
MCOL = {'DTC': (0.0, 0.70, 0.0), 'CM': (0.0, 0.55, 1.0), 'PN': (0.9, 0.0, 0.9),
        'CSPV': (1.0, 0.80, 0.0)}
MDESC = {'DTC': 'DTC: longest vertical segment across the cerebellum',
         'CM': 'CM: median length of the cisterna magna cut by the rays from the skull centre within the sector around the midline (dashed grey)',
         'PN': 'PN: median length of the nuchal fold cut by the same rays; the ray drawn is the one closest to the median',
         'CSPV': 'CSPV: longest vertical segment of the dark interior of the cavum where the skull axis crosses it'}


def page(pdf, case, image, spacing, ann, frame, hand, pad=60):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from skimage.measure import find_contours
    g = gray(image)
    union = np.any([m for a in ann.values() for m in a.values()], axis=0)
    ys, xs = np.nonzero(union)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, g.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, g.shape[1])
    small, _ = img_shrink(g[y0:y1, x0:x1], max_px=520)
    point, u, v, _ = frame
    sx, sy = spacing
    # skull axis in pixels, drawn across the crop
    c = point / np.array([sx, sy]); du = u / np.array([sx, sy]); du = du / np.linalg.norm(du)
    L = max(x1 - x0, y1 - y0) * 2
    axis_px = np.array([c - L * du, c + L * du])

    obs = sorted(o for o in ann if o != NETWORK) + ([NETWORK] if NETWORK in ann else [])
    # Panels are placed at exact positions (inches), so the title above and the two lines of
    # values below each image always fit, whatever the shape of the crop.
    W, H = 11.69, 8.27
    top_in, bottom_in, side_in, extra_in = 0.95, 0.60, 0.35, 0.85
    aspect = (x1 - x0) / (y1 - y0)
    avail = H - top_in - bottom_in
    pw = min((W - 2 * side_in) / 3 - 0.10, (avail / 2 - extra_in) * aspect)
    ph = pw / aspect
    gap_x = (W - 2 * side_in - 3 * pw) / 2
    fig = plt.figure(figsize=(W, H))
    for i, o in enumerate(obs):
        r, col = divmod(i, 3)
        left = side_in + col * (pw + gap_x)
        top = H - top_in - r * (ph + extra_in)
        ax = fig.add_axes([left / W, (top - ph) / H, pw / W, ph / H])
        ax.imshow(small, cmap='gray', vmin=0, vmax=1, extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5),
                  interpolation='nearest')
        for st in STRUCTURES:
            m = ann[o].get(st)
            if m is not None and m.any():
                for cnt in find_contours(m[y0:y1, x0:x1].astype(float), 0.5):
                    ax.plot(cnt[:, 1] + x0, cnt[:, 0] + y0, color=STRUCT_COLOURS[st], lw=0.6, alpha=0.8)
        import fetal_biometry
        cmode = fetal_biometry.CM_MODE
        if fetal_biometry.REGION == 'interior':
            for st in (('cavum',) if cmode == 'sector' else ('cisterna_magna', 'cavum')):   # dark interior used
                m = ann[o].get(st)
                if m is not None and m.any():
                    inner = fetal_biometry.region(m, image, spacing)
                    for cnt in find_contours(inner[y0:y1, x0:x1].astype(float), 0.5):
                        ax.plot(cnt[:, 1] + x0, cnt[:, 0] + y0, color='white', lw=0.6, ls=':', alpha=0.9)
        ax.plot(axis_px[:, 0], axis_px[:, 1], color='white', lw=0.8, ls='--', alpha=0.7)
        if 'sector' in (cmode, fetal_biometry.PN_MODE):    # edges of the sector of rays used for CM and PN
            ref = ann[o].get('nuchal_fold')
            if ref is None or not ref.any():
                ref = ann[o].get('cisterna_magna')
            if ref is not None and ref.any():
                ctr = frame[3] if frame[3] is not None else frame[0]
                d0 = fetal_biometry.sector_direction(ref, spacing, ctr, frame[1])
                half = np.deg2rad(fetal_biometry.SECTOR_DEG)
                c_px = np.asarray(ctr) / np.array([sx, sy])
                for sgn in (-1, 1):
                    a = np.arctan2(d0[1], d0[0]) + sgn * half
                    d = np.array([np.cos(a), np.sin(a)]) / np.array([sx, sy]); d = d / np.linalg.norm(d)
                    ax.plot([c_px[0], c_px[0] + L * d[0]], [c_px[1], c_px[1] + L * d[1]], color='0.75', lw=0.7, ls='--', alpha=0.8)
        segs = measure_frame(ann[o], spacing, *frame, image=image)
        lines = []
        for k in MEASURES:
            sg = segs[k]
            if sg.p0 is not None and np.isfinite(sg.length_mm):
                (ax0, ay0), (ax1, ay1) = sg.p0, sg.p1
                ax.plot([ax0, ax1], [ay0, ay1], color=MCOL[k], lw=2.0, solid_capstyle='butt')
                ax.plot([ax0, ax1], [ay0, ay1], 'o', color=MCOL[k], ms=2.5)
            hv = hand.get((case, o, k), np.nan) if o != NETWORK else np.nan
            val = '-' if not np.isfinite(sg.length_mm) else '%.1f' % sg.length_mm
            lines.append('%s %s%s' % (k, val, '' if not np.isfinite(hv) else ' (%.1f)' % hv))
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title('Network (segmentation)' if o == NETWORK else '%s (annotation)' % o, fontsize=10, pad=4)
        ax.text(0.5, -0.025, '   '.join(lines[:2]) + '\n' + '   '.join(lines[2:]), transform=ax.transAxes,
                ha='center', va='top', fontsize=7.5)
    handles = [Line2D([0], [0], color=MCOL[k], lw=2.5, label=k) for k in MEASURES] + \
              [Line2D([0], [0], color='0.4', lw=1, ls='--', label='skull axis')]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(0.99, 0.985), ncol=6, fontsize=8, frameon=False)
    fig.text(0.02, 0.975, 'Case %s' % case, ha='left', va='top', fontsize=14, fontweight='bold')
    fig.text(0.02, 0.012, 'Automatic value in mm, hand measurement by the same doctor in brackets. '
             + ('Dotted white: dark interior used for CSPV. ' if __import__('fetal_biometry').REGION == 'interior' and __import__('fetal_biometry').CM_MODE == 'sector' else '')
             + ('Dotted white: dark interior used for CM and CSPV. ' if __import__('fetal_biometry').REGION == 'interior' and __import__('fetal_biometry').CM_MODE == 'axis' else '')
             + ('Dashed grey: sector of +-%g degrees around the midline used for CM and PN. ' % __import__('fetal_biometry').SECTOR_DEG if 'sector' in (__import__('fetal_biometry').CM_MODE, __import__('fetal_biometry').PN_MODE) else '')
             + '; '.join(MDESC[k] for k in MEASURES) + '.', fontsize=6.5, va='bottom', wrap=True)
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root')
    p.add_argument('--dicom', default='Cerebel_dicom_anonim')
    p.add_argument('--network')
    p.add_argument('--ellipsenet', required=True)
    p.add_argument('--hc18', required=True)
    p.add_argument('--hand', help='hand_measurements.csv: case, observer, measure, value_mm')
    p.add_argument('--out', default='biometry_casebook.pdf')
    p.add_argument('--cm', choices=['sector', 'axis'], default='sector', help='CM definition (see compare_biometry_methods.py)')
    p.add_argument('--sector-deg', type=float, default=20.0, help='half-angle of the sector of rays around the midline (degrees)')
    p.add_argument('--pn', choices=['sector', 'midline', 'median', 'longest'], default='sector', help='PN definition (see compare_biometry_methods.py)')
    p.add_argument('--region', choices=['interior', 'mask'], default='interior',
                   help='CSPV (and CM with --cm axis) on the dark interior of the structure (default) or on the whole outline')
    p.add_argument('--tcd-iters', type=int, default=1000)
    p.add_argument('--tcd-init', type=int, default=32)
    p.add_argument('--close-deg', type=float, default=10.0)
    args = p.parse_args()
    import fetal_biometry
    fetal_biometry.PN_MODE = args.pn
    fetal_biometry.REGION = args.region
    fetal_biometry.CM_MODE = args.cm
    fetal_biometry.SECTOR_DEG = args.sector_deg
    if args.cm == 'axis':
        MDESC['CM'] = ('CM: dark interior of the cisterna magna cut along the skull axis' if args.region == 'interior'
                       else 'CM: cisterna magna cut along the skull axis')
    if args.region == 'mask':
        MDESC['CSPV'] = 'CSPV: longest vertical segment of the cavum where the skull axis crosses it'
    if args.pn == 'longest':
        MDESC['PN'] = 'PN: longest piece of the nuchal fold cut by a ray from the skull centre'
    elif args.pn == 'median':
        MDESC['PN'] = 'PN: median length of the nuchal fold cut by the rays from the skull centre'
    elif args.pn == 'midline':
        MDESC['PN'] = 'PN: nuchal fold cut along the skull axis (the midline)'
    if 'sector' in (args.cm, args.pn):
        MDESC['CM' if args.cm == 'sector' else 'PN'] = MDESC['CM' if args.cm == 'sector' else 'PN'].replace('within the sector', 'within +-%g degrees' % args.sector_deg)

    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.backends.backend_pdf import PdfPages
    ell = {'ellipsenet': read_ellipses(args.ellipsenet), 'hc18_unet': read_ellipses(args.hc18)}
    hand = {}
    if args.hand:
        h = pd.read_csv(args.hand, dtype={'case': str})
        hand = {(r.case, r.observer, r.measure): r.value_mm for r in h.itertuples()}
    observers, cases = list_study(args.root)
    cases = sorted(cases, key=lambda c: [float(x) for x in c.split('.')])
    with PdfPages(args.out) as pdf:
        for case in cases:
            image, spacing, ann = load_case(args.root, observers, case, args.dicom, args.network)
            if ann is None or not ann:
                continue
            frame, _ = case_frame(case, ann, spacing, ell, args.tcd_init, args.tcd_iters, args.close_deg)
            if frame is None:
                print('no skull axis, page skipped:', case)
                continue
            page(pdf, case, image, spacing, ann, frame, hand)
            print('page', case)
        pdf.infodict()['Title'] = 'Inter-observer study: automatic biometries per case'
    print('Saved', args.out)


if __name__ == '__main__':
    main()
