"""
train_test_study.py
Train FCN-ResNet50 on Anna's annotations and segment the inter-observer study
images, so the network can be compared with the five observers
(segmentation_agreement.py --network <predictions folder>).

Split
  - Test: every patient that appears in the study folder
    ("Estudi compartiu expertVSnoexpert/<observer>/<case>.xcf"). A patient is
    the part of the case name before the first dot (102.1 -> 102), as in
    foetal_yago.run_pipeline, so other images of the same patient are also
    kept out of training.
  - Training / validation: all other patients in the annotation folder,
    split by patient (default 80 / 20).
  - Guard: a training/validation image is discarded if any of the four
    area structures (cavum, cerebellum, cisterna magna, nuchal fold) is
    missing or empty. Discarded images are listed in the log.

Reuses the repo code as-is: foetal_yago.run_pipeline (XCF -> label PNG +
DICOM), datasets.FetalDataset, modelsYago.FCN_ResNet50 and BaseModel.fit /
save_model / load_model / inference, with the same settings as the
fcn-resnet50 entry in foetal_yago.py (lr 1e-4, pretrained, 10 epochs,
patience 5, batch 1).

    python train_test_study.py \
        --annotations "Anotacions 2026Anna" \
        --study "Estudi compartiu expertVSnoexpert" \
        --dicom Cerebel_dicom_anonim \
        --processed ProcessedDataAnna \
        --out StudyPredictions/fcn-resnet50

Outputs in --out:
  <case>.png          predicted label map (1 cavum, 2 cerebellum,
                      3 cisterna magna, 4 nuchal fold), original resolution
  <case>_overlay.png  prediction over the image, for a visual check
  split.csv           patient and image lists of each set, and discarded images
  fcn-resnet50.pt     trained weights (reloaded instead of retraining)
"""
import os
import argparse

import numpy as np
import pandas as pd

STRUCTURE_LAYERS = ['cavum', 'cerebel', 'cisterna magna', 'plec nucal']
CLASSES = ['background', 'cavum', 'cerebellum', 'cisterna magna', 'nuchal fold']


# ----------------------------------------------------------------- split + guard
def patient_of(case):
    """102.1 -> 102 (same rule as foetal_yago.run_pipeline)."""
    return str(case).split('.')[0]


def study_cases(study_root):
    cases = set()
    for d in os.listdir(study_root):
        p = os.path.join(study_root, d)
        if os.path.isdir(p):
            cases |= {f[:-4] for f in os.listdir(p) if f.endswith('.xcf')}
    return sorted(cases)


def missing_structures(label_map, n_structures=len(STRUCTURE_LAYERS)):
    """Class indices (1..n) absent from a label map."""
    present = set(np.unique(label_map).tolist())
    return [k for k in range(1, n_structures + 1) if k not in present]


def split_patients(global_dict, test_patients, val_fraction=0.2, seed=42):
    """global_dict: patient -> list of (image, mask, case). Returns
    (train_patients, val_patients, test_patients_found, discarded) where
    discarded is a list of (case, reason) for images dropped by the guard."""
    discarded = []
    clean = {}
    for pat, items in global_dict.items():
        if pat in test_patients:
            continue
        keep = []
        for image, mask, case in items:
            miss = missing_structures(mask)
            if miss:
                discarded.append((case, 'missing ' + ', '.join(CLASSES[k] for k in miss)))
            else:
                keep.append((image, mask, case))
        if keep:
            clean[pat] = keep
    pats = sorted(clean)
    rng = np.random.RandomState(seed)
    rng.shuffle(pats)
    n_val = max(1, int(round(val_fraction * len(pats)))) if len(pats) > 1 else 0
    val, train = sorted(pats[:n_val]), sorted(pats[n_val:])
    found_test = sorted(p for p in global_dict if p in test_patients)
    return train, val, found_test, discarded, clean


# ----------------------------------------------------------------- data loading
def load_annotations(args):
    """Run the repo's pipeline on the annotation folder and return
    patient -> list of (pixel_array, label_map, case)."""
    import foetal_yago as fy
    # Area-only: switch off the curve (midline) branch that foetal_yago
    # enables at import time, otherwise images without a midline are dropped.
    fy.ACTIVE_SPEC = None
    fy.CURVE_STRUCTURES = []

    files = fy.get_xcf_files(args.annotations)
    done = all(os.path.exists(os.path.join(args.processed, f[:-4] + '.png')) for f in files)
    mode = 'load_only' if (done and not args.reprocess) else 'full'
    print('Annotations: {} XCF files, mode {}'.format(len(files), mode))
    os.makedirs(args.debug, exist_ok=True)
    fy.run_pipeline(mode, args.annotations, args.dicom, args.processed, args.debug,
                    STRUCTURE_LAYERS, active_spec=None, verbose=False)

    # Re-read with case names attached (run_pipeline's dict drops them).
    out = {}
    for f in files:
        case = f[:-4]
        r = fy.load_processed_subject(case, args.processed)
        if r is not None:
            _, _, pixel_array, label_map = r
            out.setdefault(patient_of(case), []).append((pixel_array, label_map, case))
    return out


def read_image(path):
    import pydicom
    return pydicom.dcmread(path).pixel_array


# ----------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--annotations', default='Anotacions 2026Anna')
    p.add_argument('--study', default='Estudi compartiu expertVSnoexpert')
    p.add_argument('--dicom', default='Cerebel_dicom_anonim')
    p.add_argument('--processed', default='ProcessedDataAnna')
    p.add_argument('--debug', default='outDebug')
    p.add_argument('--out', default='StudyPredictions/fcn-resnet50')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--val', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--reprocess', action='store_true', help='rebuild label PNGs from the XCFs')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    from torch.utils.data import DataLoader
    from datasets import FetalDataset
    from modelsYago import FCN_ResNet50

    cases_test = study_cases(args.study)
    test_patients = {patient_of(c) for c in cases_test}
    print('Study: {} images from {} patients -> test set'.format(len(cases_test), len(test_patients)))

    global_dict = load_annotations(args)
    train_p, val_p, found_test, discarded, clean = split_patients(
        global_dict, test_patients, args.val, args.seed)

    n_img = lambda ps: sum(len(clean[x]) for x in ps)
    print('Training:   {} patients, {} images'.format(len(train_p), n_img(train_p)))
    print('Validation: {} patients, {} images'.format(len(val_p), n_img(val_p)))
    print('Test patients also in the annotation folder (excluded from training): {}'.format(len(found_test)))
    print('Discarded by the guard: {} images'.format(len(discarded)))
    for case, why in discarded:
        print('   ', case, '-', why)

    rows = ([dict(set='train', patient=x, case=c) for x in train_p for _, _, c in clean[x]] +
            [dict(set='validation', patient=x, case=c) for x in val_p for _, _, c in clean[x]] +
            [dict(set='test', patient=patient_of(c), case=c) for c in cases_test] +
            [dict(set='discarded', patient=patient_of(c), case=c, reason=r) for c, r in discarded])
    pd.DataFrame(rows).to_csv(os.path.join(args.out, 'split.csv'), index=False)

    # ---- train (or reload)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    net = FCN_ResNet50(n_inputs=3, n_outputs=len(CLASSES), lr=args.lr, pretrained=True)
    net.init = False
    model_path = os.path.join(args.out, 'fcn-resnet50.pt')
    try:
        net.load_model(model_path)
        print('Loaded', model_path)
    except IOError:
        tr = FetalDataset([im for x in train_p for im, _, _ in clean[x]],
                          [m for x in train_p for _, m, _ in clean[x]])
        va = FetalDataset([im for x in val_p for im, _, _ in clean[x]],
                          [m for x in val_p for _, m, _ in clean[x]])
        net.train()
        net.fit(DataLoader(tr, 1, shuffle=True), DataLoader(va, 1),
                epochs=args.epochs, patience=args.patience)
        net.save_model(model_path)
        print('Saved', model_path)

    # ---- predict the study images at their original resolution
    import cv2
    net.eval()
    for case in cases_test:
        path = os.path.join(args.dicom, case + '.dcm')
        if not os.path.exists(path):
            print('MISSING DICOM for test case', case)
            continue
        image = read_image(path)
        x, _ = FetalDataset([image], [np.zeros(image.shape[:2], np.int64)])[0]
        pred = np.argmax(net.inference(x[None])[0], axis=0).astype(np.uint8)
        cv2.imwrite(os.path.join(args.out, case + '.png'), pred)

        g = np.asarray(image, float)
        g = g.mean(-1) if g.ndim == 3 else g
        g = (255 * (g - g.min()) / max(np.ptp(g), 1)).astype(np.uint8)
        ov = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        colours = [(0, 200, 255), (0, 200, 0), (255, 160, 0), (255, 0, 255)]
        for k, col in enumerate(colours, start=1):
            cnts, _ = cv2.findContours((pred == k).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ov, cnts, -1, col, 2)
        cv2.imwrite(os.path.join(args.out, case + '_overlay.png'), ov)
        print('predicted', case, '| missing classes:',
              [CLASSES[k] for k in missing_structures(pred)] or 'none')
    print('Predictions in', args.out)


if __name__ == '__main__':
    main()
