"""
make_casebook.py
PDF with one page per case of the inter-observer study: the original image,
the consensus of the doctors (STAPLE), every doctor's segmentation and the
network's, each structure in its own colour.

    python make_casebook.py "Estudi compartiu expertVSnoexpert" \
        --network StudyPredictions/fcn-resnet50 --dicom Cerebel_dicom_anonim \
        --agreement agreement_results_net --out casebook.pdf

The annotations are read exactly as in segmentation_agreement.py (open
outlines closed, empty layers left out, largest piece of the network
prediction). The first panel is the whole image with the zoomed area marked;
the others are zoomed on the structures. With --agreement, each panel shows
its Dice vs the consensus per structure, as in consensus_agreement.csv
(leave-one-out for doctors); annotations that were repaired when read are
listed at the bottom of the page.
"""
import os
import argparse

import numpy as np
import pandas as pd

from segmentation_agreement import (read_xcf, read_network, staple, roi,
                                    STRUCTURES, NETWORK)

COLOURS = {'cerebellum': (0.0, 0.78, 0.0), 'cisterna_magna': (0.0, 0.63, 1.0),
           'cavum': (1.0, 0.78, 0.0), 'nuchal_fold': (1.0, 0.0, 1.0)}
LABEL = {'cerebellum': 'Cerebellum', 'cisterna_magna': 'Cisterna magna',
         'cavum': 'Cavum', 'nuchal_fold': 'Nuchal fold'}
SHORT = {'cerebellum': 'cer', 'cisterna_magna': 'CM', 'cavum': 'cav', 'nuchal_fold': 'NF'}


def gray(img):
    g = np.asarray(img, float)
    if g.ndim == 3:
        g = g.mean(axis=-1)
    return (g - g.min()) / max(np.ptp(g), 1e-6)


def overlay(g, masks, alpha=0.35):
    """RGB image with each structure filled semi-transparently and outlined."""
    from scipy.ndimage import binary_erosion
    rgb = np.repeat(g[..., None], 3, axis=2)
    for s in STRUCTURES:
        m = masks.get(s)
        if m is None or not m.any():
            continue
        col = np.array(COLOURS[s])
        rgb[m] = (1 - alpha) * rgb[m] + alpha * col
        edge = m & ~binary_erosion(m, iterations=2)
        rgb[edge] = col
    return rgb


def shrink(img, max_px=420):
    """Downsample an image to the resolution it is shown at (keeps the PDF small)."""
    import cv2
    h, w = img.shape[:2]
    f = min(1.0, max_px / max(h, w))
    if f >= 1.0:
        return img, 1.0
    return cv2.resize(img.astype(np.float32), (max(1, int(w * f)), max(1, int(h * f))),
                      interpolation=cv2.INTER_AREA), f


def consensus_masks(ann):
    """STAPLE consensus of the doctors per structure, over the same region as
    segmentation_agreement (around everything any observer drew)."""
    docs = [o for o in ann if o != NETWORK]
    out = {}
    for s in STRUCTURES:
        ms = [ann[o][s] for o in docs if s in ann[o]]
        if len(ms) < 2:
            continue
        R = roi(np.stack([ann[o][s] for o in ann if s in ann[o]]))
        full = np.zeros(ms[0].shape, bool)
        if R.any():
            W, _, _ = staple(np.stack(ms)[:, R])
            full[R] = W >= 0.5
        out[s] = full
    return out


def page(pdf, case, g, ann, cons, dice, fixes, pad=60):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Patch
    union = np.any([m for a in list(ann.values()) + [cons] for m in a.values()], axis=0) \
        if (ann or cons) else np.zeros(g.shape, bool)
    if union.any():
        ys, xs = np.nonzero(union)
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, g.shape[0])
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, g.shape[1])
    else:
        y0, y1, x0, x1 = 0, g.shape[0], 0, g.shape[1]
    crop = (slice(y0, y1), slice(x0, x1))

    obs = sorted([o for o in ann if o != NETWORK]) + ([NETWORK] if NETWORK in ann else [])
    panels = [('Original image', None), ('Consensus of the doctors', cons)] + \
             [(('Automatic (network)' if o == NETWORK else o), ann[o]) for o in obs]
    cols = 4
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11.69, 8.27))     # A4 landscape
    axes = np.atleast_1d(axes).ravel()
    for i, (ax, (title, masks)) in enumerate(zip(axes, panels)):
        if masks is None:
            small, f = shrink(g)
            ax.imshow(small, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax.add_patch(Rectangle((x0 * f, y0 * f), (x1 - x0) * f - 1, (y1 - y0) * f - 1,
                                   fill=False, ec='red', ls='--', lw=1.2))
        else:
            ax.imshow(np.clip(shrink(overlay(g, masks)[crop])[0], 0, 1), interpolation='nearest')
        ax.set_title(title, fontsize=10, fontweight='bold' if i == 1 else 'normal')
        o = obs[i - 2] if i >= 2 else None
        if o is not None and dice is not None:
            d = dice.get(o, {})
            txt = '  '.join('{} {}'.format(SHORT[s], '{:.2f}'.format(d[s]) if s in d else '-')
                            for s in STRUCTURES)
            ax.text(0.5, -0.02, 'Dice ' + txt, transform=ax.transAxes, ha='center', va='top', fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes[len(panels):]:
        ax.axis('off')
    handles = [Patch(facecolor=COLOURS[s], label=LABEL[s]) for s in STRUCTURES]
    fig.legend(handles=handles, loc='upper right', ncol=4, fontsize=8, frameon=False)
    fig.suptitle('Case {}'.format(case), x=0.02, ha='left', fontsize=14, fontweight='bold')
    note = []
    if fixes:
        note.append('Repaired when read: ' + '; '.join(fixes))
    if dice is not None:
        note.append('Dice vs the consensus of the other doctors (doctors) or of all doctors (network), '
                    'from consensus_agreement.csv.')
    if note:
        fig.text(0.02, 0.01, '\n'.join(note), fontsize=7, va='bottom')
    fig.tight_layout(rect=(0, 0.05 if note else 0, 1, 0.94))
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root')
    p.add_argument('--network')
    p.add_argument('--dicom', default='Cerebel_dicom_anonim')
    p.add_argument('--agreement', help='folder with consensus_agreement.csv (optional)')
    p.add_argument('--out', default='casebook.pdf')
    args = p.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.backends.backend_pdf import PdfPages
    from fetal_biometry import read_dicom

    observers = sorted(d for d in os.listdir(args.root)
                       if os.path.isdir(os.path.join(args.root, d))
                       and any(f.endswith('.xcf') for f in os.listdir(os.path.join(args.root, d))))
    cases = sorted({f[:-4] for o in observers for f in os.listdir(os.path.join(args.root, o))
                    if f.endswith('.xcf')}, key=lambda c: [float(x) for x in c.split('.')])
    ca = None
    if args.agreement:
        path = os.path.join(args.agreement, 'consensus_agreement.csv')
        if os.path.exists(path):
            ca = pd.read_csv(path, dtype={'case': str})
        else:
            print('no', path, '- pages without Dice values')

    with PdfPages(args.out) as pdf:
        for case in cases:
            dpath = os.path.join(args.dicom, case + '.dcm')
            if not os.path.exists(dpath):
                print('MISSING DICOM, page skipped:', case)
                continue
            image, _ = read_dicom(dpath)
            g = gray(image)
            ann, fixes = {}, []
            for o in observers:
                xp = os.path.join(args.root, o, case + '.xcf')
                if os.path.exists(xp):
                    log = []
                    ann[o] = read_xcf(xp, log=log)
                    fixes += ['{} {}: {}'.format(o, LABEL[r['structure']].lower(), r['issue']) for r in log]
            if args.network:
                log = []
                net = read_network(args.network, case, g.shape, log)
                if net is not None:
                    ann[NETWORK] = net
                    fixes += ['network {}: {}'.format(LABEL[r['structure']].lower(),
                                                      r['issue'].replace('network: ', '')) for r in log]
            dice = None
            if ca is not None:
                sub = ca[ca.case == case]
                dice = {o: dict(zip(gr.structure, gr.dice_vs_consensus)) for o, gr in sub.groupby('observer')}
            page(pdf, case, g, ann, consensus_masks(ann), dice, fixes)
            print('page', case)
        info = pdf.infodict()
        info['Title'] = 'Inter-observer study: segmentations per case'
    print('Saved', args.out)


if __name__ == '__main__':
    main()
