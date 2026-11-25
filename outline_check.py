"""
outline_check.py
Does the width of the drawn outline explain part of the difference between the
automatic biometries and the hand measurements?

The annotations are outlines drawn with a brush and then filled. The automatic
DTC (and CM) is measured on the filled region, so it reaches the outer edge of
the brush stroke on both sides; calipers placed by hand do not include the
stroke. This script:
  - measures the width of the brush stroke in each doctor's cerebellum and
    cisterna magna layers (as drawn, before filling);
  - recomputes DTC and CM on the region bounded by the centre line of the
    stroke (filled region shrunk by half the stroke width) and by its inner
    edge (shrunk by the whole width), in the same consensus skull frame as
    compare_biometry_methods.py;
  - compares the three versions with each doctor's own hand measurement.

    python outline_check.py "Estudi compartiu expertVSnoexpert" --dicom Cerebel_dicom_anonim \
        --ellipsenet skull_ellipses.csv --hc18 OOO_ellipse_params.csv \
        --hand hand_measurements.csv --out outline_check

hand_measurements.csv: case, observer, measure, value_mm (measure DTC, CM, PN, CSPV; other rows are ignored).
Layers that were painted as solid regions (not drawn as outlines) have no
stroke width; for them only the filled version is given.

Outputs in --out: outline_check.csv (one row per case, doctor and structure)
and a printed summary per doctor.
"""
import os
import argparse

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, binary_fill_holes
from skimage.morphology import skeletonize

from segmentation_agreement import read_xcf_raw, fill_outline, NETWORK
from fetal_biometry import longest_parallel, longest_on_axis
from compare_biometry_methods import read_ellipses, list_study, load_case, case_frame

STRUCT = {'cerebellum': 'DTC', 'cisterna_magna': 'CM'}


def stroke_width(raw):
    """Width in pixels of a drawn outline (its area divided by the length of its
    centre line), or NaN if the layer is a painted region rather than an outline."""
    if not raw.any():
        return np.nan
    filled = binary_fill_holes(raw)
    if filled.sum() <= 1.2 * raw.sum():            # filling adds nothing: painted, not outlined
        repaired = fill_outline(raw)
        if repaired.sum() <= 1.2 * raw.sum():
            return np.nan
    sk = skeletonize(raw).astype(np.uint8)
    if not sk.any():
        return np.nan
    orth = (sk[:, 1:] & sk[:, :-1]).sum() + (sk[1:, :] & sk[:-1, :]).sum()
    # diagonal steps that are not already joined through an orthogonal neighbour
    d1 = sk[1:, 1:] & sk[:-1, :-1] & ~(sk[:-1, 1:] | sk[1:, :-1])
    d2 = sk[1:, :-1] & sk[:-1, 1:] & ~(sk[:-1, :-1] | sk[1:, 1:])
    length = orth + np.sqrt(2) * (d1.sum() + d2.sum())
    return float(raw.sum() / length) if length > 0 else np.nan


def shrink(filled, by_px):
    """Filled region with its border moved inwards by by_px pixels."""
    return distance_transform_edt(filled) > by_px


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root')
    p.add_argument('--dicom', default='Cerebel_dicom_anonim')
    p.add_argument('--ellipsenet', required=True)
    p.add_argument('--hc18', required=True)
    p.add_argument('--hand', required=True)
    p.add_argument('--out', default='outline_check')
    p.add_argument('--tcd-iters', type=int, default=1000)
    p.add_argument('--tcd-init', type=int, default=32)
    p.add_argument('--close-deg', type=float, default=10.0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ell = {'ellipsenet': read_ellipses(args.ellipsenet), 'hc18_unet': read_ellipses(args.hc18)}
    hand = pd.read_csv(args.hand, dtype={'case': str}).set_index(['case', 'observer', 'measure']).value_mm
    observers, cases = list_study(args.root)
    rows = []
    for case in cases:
        image, spacing, ann = load_case(args.root, observers, case, args.dicom)
        if ann is None:
            continue
        frame, _ = case_frame(case, ann, spacing, ell, args.tcd_init, args.tcd_iters, args.close_deg)
        if frame is None:
            continue
        point, u, v, _ = frame
        for o in observers:
            if o not in ann:
                continue
            raw = read_xcf_raw(os.path.join(args.root, o, case + '.xcf'))
            for s, meas in STRUCT.items():
                if s not in ann[o]:
                    continue
                filled = ann[o][s]
                w = stroke_width(raw.get(s, np.zeros_like(filled)))
                measure = (lambda m: longest_parallel(m, spacing, v)) if meas == 'DTC' else \
                          (lambda m: longest_on_axis(m, spacing, point, u))
                vals = {'filled': measure(filled).length_mm}
                for name, k in (('centre_line', 0.5), ('inner_edge', 1.0)):
                    vals[name] = measure(shrink(filled, k * w)).length_mm if np.isfinite(w) else np.nan
                h = hand.get((case, o, meas), np.nan)
                rows.append(dict(case=case, doctor=o, structure=s, measure=meas,
                                 drawn='outline' if np.isfinite(w) else 'painted',
                                 stroke_width_px=w, stroke_width_mm=w * float(np.mean(spacing)),
                                 auto_filled_mm=vals['filled'], auto_centre_line_mm=vals['centre_line'],
                                 auto_inner_edge_mm=vals['inner_edge'], hand_mm=h))
        print('done', case)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, 'outline_check.csv'), index=False)
    print('\nStroke width and automatic minus hand measurement, mean over cases (mm, and % of the hand value)')
    for meas in STRUCT.values():
        x = df[df.measure == meas]
        print('== %s' % meas)
        for o, g in x.groupby('doctor'):
            line = '  %-7s strokes: %d outlines, %d painted, median width %.1f px (%.2f mm)' % (
                o, (g.drawn == 'outline').sum(), (g.drawn == 'painted').sum(),
                g.stroke_width_px.median(), g.stroke_width_mm.median())
            for col, lab in (('auto_filled_mm', 'outer edge'), ('auto_centre_line_mm', 'centre line'),
                             ('auto_inner_edge_mm', 'inner edge')):
                d = (g[col] - g.hand_mm).dropna()
                if len(d):
                    line += ' | %s %+.2f (%+.1f%%)' % (lab, d.mean(), 100 * (d / g.hand_mm[d.index]).mean())
            print(line)
    print('\nResults in', args.out)


if __name__ == '__main__':
    main()
