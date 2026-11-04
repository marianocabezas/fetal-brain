"""
review_problem_cases.py
Detailed review of the cases where an observer (or the network) disagrees
strongly with the consensus, as reported by segmentation_agreement.py.

For every (case, structure) where someone's Dice vs the consensus is below
--threshold it:
  - rebuilds the STAPLE consensus of the doctors for every structure,
  - describes each flagged annotation: area vs the consensus, how much of it
    lies on the consensus, distance between centres in mm, and whether it
    sits on the consensus of ANOTHER structure (a likely layer mix-up),
  - gives an automatic hint (empty / layer mix-up / different place /
    over- or under-segmented / boundary disagreement),
  - draws one figure: the image cropped around the structure, one panel per
    observer (and the network) with its outline in colour and, in white, the
    consensus it is compared with (the other doctors for a doctor, as in
    consensus_agreement.csv; all doctors for the network); flagged panels
    have a red title.

    python review_problem_cases.py "Estudi compartiu expertVSnoexpert" \
        --agreement agreement_results_net --network StudyPredictions/fcn-resnet50 \
        --dicom Cerebel_dicom_anonim --out problem_review

Outputs in --out:
    problem_cases.csv            one row per flagged annotation, with the hint
    review_<case>_<structure>.png
Needs segmentation_agreement.py (and fetal_biometry.py for the DICOM
reading) in the same folder.
"""
import os
import argparse

import numpy as np
import pandas as pd

from segmentation_agreement import (read_xcf, read_network, staple, roi, dice,
                                    STRUCTURES, NETWORK)

PANEL_COLOURS = ['tab:orange', 'tab:green', 'tab:blue', 'tab:purple', 'tab:brown',
                 'tab:pink', 'tab:olive', 'tab:cyan']


def consensus_of(masks, roi_masks=None):
    """STAPLE of a list of masks (doctors only), computed in the same region as
    segmentation_agreement.py: around everything any observer drew
    (roi_masks, the network included), so the values match its CSV."""
    st = np.stack(masks)
    R = roi(np.stack(roi_masks) if roi_masks else st)
    full = np.zeros(st.shape[1:], bool)
    if R.any():
        W, _, _ = staple(st[:, R])
        full[R] = W >= 0.5
    return full


def centre(m):
    ys, xs = np.nonzero(m)
    return np.array([xs.mean(), ys.mean()]) if len(xs) else None


def describe(mask, cons, other_cons, spacing):
    """Numbers and an automatic hint for one annotation vs the consensus."""
    a, c = int(mask.sum()), int(cons.sum())
    row = dict(area_px=a, consensus_area_px=c,
               dice=dice(mask, cons) if (a + c) else np.nan,
               area_ratio=a / c if c else np.nan,
               frac_on_consensus=np.logical_and(mask, cons).sum() / a if a else np.nan)
    ca, cc = centre(mask), centre(cons)
    sp = spacing if spacing is not None else np.array([1.0, 1.0])
    row['centre_dist_mm'] = (np.hypot(*((ca - cc) * sp)) if ca is not None and cc is not None
                             else np.nan)
    # fraction of this annotation lying on the consensus of each other structure
    on_other = {t: (np.logical_and(mask, m).sum() / a if a else 0.0) for t, m in other_cons.items()}
    best_other = max(on_other, key=on_other.get) if on_other else None
    row['best_other_structure'] = best_other
    row['frac_on_other'] = on_other.get(best_other, np.nan) if best_other else np.nan

    if a == 0:
        hint = 'empty: nothing segmented for this structure'
    elif c == 0:
        hint = 'no consensus (doctors did not agree it exists here)'
    elif best_other and row['frac_on_other'] > 0.5 and row['frac_on_consensus'] < 0.3:
        hint = 'likely layer mix-up: drawn on the {}'.format(best_other)
    elif row['frac_on_consensus'] < 0.1:
        hint = 'drawn in a different place ({:.1f} {} from the consensus)'.format(
            row['centre_dist_mm'], 'mm' if spacing is not None else 'px')
    elif (row['frac_on_consensus'] < 0.5 and ca is not None and cc is not None
          and np.hypot(*(ca - cc)) > 0.5 * 2 * np.sqrt(c / np.pi)):
        hint = 'largely a different region ({:.0%} of it on the consensus, centre {:.1f} {} away)'.format(
            row['frac_on_consensus'], row['centre_dist_mm'], 'mm' if spacing is not None else 'px')
    elif row['area_ratio'] > 2:
        hint = 'over-segmented ({:.1f} x the consensus area)'.format(row['area_ratio'])
    elif row['area_ratio'] < 0.5:
        hint = 'under-segmented ({:.0%} of the consensus area)'.format(row['area_ratio'])
    else:
        hint = 'boundary disagreement (similar size and place, partial overlap)'
    row['hint'] = hint
    return row


def load_case(root, observers, case, network):
    ann = {}
    for o in observers:
        p = os.path.join(root, o, case + '.xcf')
        if os.path.exists(p):
            ann[o] = read_xcf(p)
    shape = next((m.shape for a in ann.values() for m in a.values()), None)
    if network and shape is not None:
        net = read_network(network, case, shape)
        if net is not None:
            ann[NETWORK] = net
    return ann, shape


def figure(path, image, ann, refs, s, flagged, scores, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    obs = sorted(ann, key=lambda o: (o == NETWORK, o))
    blank = np.zeros(next(iter(refs.values())).shape, bool)
    union = np.any([ann[o].get(s, blank) for o in obs] + list(refs.values()), axis=0)
    ys, xs = np.nonzero(union)
    if len(xs) == 0:
        return
    pad = 40
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, union.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, union.shape[1])
    crop = (slice(y0, y1), slice(x0, x1))
    n = len(obs)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows * (y1 - y0) / max(x1 - x0, 1) + 0.6))
    axes = np.atleast_1d(axes).ravel()
    for ax, o, col in zip(axes, obs, PANEL_COLOURS):
        if image is not None:
            ax.imshow(image[crop], cmap='gray')
        else:
            ax.imshow(np.zeros((y1 - y0, x1 - x0)), cmap='gray')
        ref = refs.get(o, blank)
        if ref.any():
            ax.contour(ref[crop], levels=[0.5], colors='white', linewidths=1.5)
        m = ann[o].get(s)
        if m is not None and m.any():
            ax.contour(m[crop], levels=[0.5], colors=col, linewidths=1.8)
        d = scores.get(o, np.nan)
        ax.set_title('{}  Dice {:.2f}'.format(o, d) if np.isfinite(d) else '{}  (none)'.format(o),
                     color='red' if o in flagged else 'black', fontsize=10)
        ax.axis('off')
    for ax in axes[n:]:
        ax.axis('off')
    fig.suptitle(title + '   (white = consensus of the other doctors; for the network, of all doctors)',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root')
    p.add_argument('--agreement', default='agreement_results_net')
    p.add_argument('--network')
    p.add_argument('--dicom', default='Cerebel_dicom_anonim')
    p.add_argument('--out', default='problem_review')
    p.add_argument('--threshold', type=float, default=0.6)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ca = pd.read_csv(os.path.join(args.agreement, 'consensus_agreement.csv'), dtype={'case': str})
    flagged = ca[ca.dice_vs_consensus < args.threshold]
    print('{} flagged annotations in {} (case, structure) pairs (Dice vs consensus < {})'.format(
        len(flagged), flagged.groupby(['case', 'structure']).ngroups, args.threshold))

    observers = sorted(d for d in os.listdir(args.root)
                       if os.path.isdir(os.path.join(args.root, d))
                       and any(f.endswith('.xcf') for f in os.listdir(os.path.join(args.root, d))))
    rows = []
    for case, g in flagged.groupby('case'):
        ann, shape = load_case(args.root, observers, case, args.network)
        if shape is None:
            continue
        image, spacing = None, None          # no DICOM: distances in px
        dpath = os.path.join(args.dicom, case + '.dcm')
        if os.path.exists(dpath):
            from fetal_biometry import read_dicom
            image, sp = read_dicom(dpath)
            spacing = np.array(sp)
        docs = [o for o in ann if o != NETWORK]
        allm = lambda t: [ann[o][t] for o in ann if t in ann[o]]
        cons = {t: consensus_of([ann[o][t] for o in docs if t in ann[o]], allm(t))
                for t in STRUCTURES if sum(t in ann[o] for o in docs) >= 2}
        for s, gs in g.groupby('structure'):
            if s not in cons:
                continue
            others = {t: m for t, m in cons.items() if t != s}
            docs_s = [d for d in docs if s in ann[d]]
            # the consensus each observer is compared with: the other doctors
            # (leave-one-out, as in consensus_agreement.csv), all doctors for the network
            refs = {}
            for o in ann:
                if o in docs_s and len(docs_s) >= 3:
                    refs[o] = consensus_of([ann[d][s] for d in docs_s if d != o], allm(s))
                else:
                    refs[o] = cons[s]
            bad = set(gs.observer)
            for o in sorted(bad):
                m = ann.get(o, {}).get(s, np.zeros(shape, bool))
                r = describe(m, refs.get(o, cons[s]), others, spacing)
                # does this observer have the same drawing in another of their own layers?
                dup = [t for t in STRUCTURES if t != s and t in ann.get(o, {})
                       and m.any() and dice(m, ann[o][t]) > 0.8]
                if dup:
                    r['hint'] += '; same shape also in their {} layer'.format(', '.join(dup))
                r.update(case=case, structure=s, observer=o)
                rows.append(r)
                print('{:>6} {:<15} {:<8} Dice {:.2f} -> {}'.format(case, s, o, r['dice'], r['hint']))
            scores = {o: dice(ann[o][s], refs[o]) if s in ann[o] else np.nan for o in ann}
            figure(os.path.join(args.out, 'review_{}_{}.png'.format(case, s)),
                   image, ann, refs, s, bad, scores, 'case {} - {}'.format(case, s))

    cols = ['case', 'structure', 'observer', 'dice', 'hint', 'area_px', 'consensus_area_px',
            'area_ratio', 'frac_on_consensus', 'centre_dist_mm', 'best_other_structure', 'frac_on_other']
    df = pd.DataFrame(rows)
    if len(df):
        df = df[cols]
    df.to_csv(os.path.join(args.out, 'problem_cases.csv'), index=False)
    if len(df):
        print('\nHints per observer:')
        print(df.assign(kind=df.hint.str.split(':| \\(|;').str[0])
                .groupby(['observer', 'kind']).size().to_string())
    print('\nResults in', args.out)


if __name__ == '__main__':
    main()
