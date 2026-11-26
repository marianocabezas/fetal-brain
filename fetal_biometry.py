"""
fetal_biometry.py
Fetal brain US biometry measured in the frame of the skull ellipse.

The skull ellipse defines the frame: "horizontal" is the direction of its
major axis and "vertical" is perpendicular to it. All values are in mm.

    DTC   longest vertical segment anywhere in the cerebellum
    CM    cisterna magna cut by the major axis of the skull ellipse
    CM    (as stated below) median over a sector of rays, see CM_MODE
    PN    nuchal fold: median, over the rays from the ellipse centre within
          +-SECTOR_DEG (20) degrees of the midline, of the piece of the whole outline
          each ray cuts (PN_MODE = 'sector'). 'midline', 'median' (all directions)
          and 'longest' give earlier definitions.
    CSPV  longest vertical segment of the cavum among the positions where the
          major axis (the midline) lies inside the cavum; the segment is the stretch
          of cavum that contains the midline point

CM is measured like PN (CM_MODE = 'sector'): median of the ray cuts of the whole
outline within +-SECTOR_DEG of the midline; CM_MODE = 'axis' cuts the structure
along the midline (earlier definition). If the midline misses the cavum, CSPV is NaN.

CSPV (and CM with CM_MODE = 'axis') is measured on the dark (fluid) interior,
not on the whole outline (REGION = 'interior', the default when the image is given): pixels inside the outline that are darker than an Otsu
threshold computed on the image inside the outline plus a 1 mm margin; bright
holes smaller than 1 mm2 inside the dark region are filled and only the largest
dark connected region is kept. REGION = 'mask' measures the whole outline.
The horizontal length of the cavum (CSPH) is no longer measured.

Segments are contiguous runs inside the structure: a line that leaves the
structure and comes back gives two segments, and only the longer counts.

Geometry is done in mm (pixel x * sx, pixel y * sy), so "perpendicular"
is correct even if the row and column spacings differ.

Inputs (pick one):
  --processed DIR     Mariano's processed folder: <case>.png label map
                      (1 cavum, 2 cerebellum, 3 cisterna magna, 4 nuchal fold)
                      + <case>.dcm. Works for model predictions saved as label
                      maps in the same format.
  --xcf DIR --dicom DIR
                      Raw GIMP annotations, read as foetal_yago.py does
                      (needs utils.py / foetal_yago.py from fetal-brain).
  --masks-csv FILE    One binary or outline PNG per structure, as in our
                      biometry.py. Columns: case, dicom, and any of cavum,
                      cerebellum, cisterna_magna, nuchal_fold, skull.

Skull ellipse (one of):
  --ellipse-csv FILE  Predicted ellipses (e.g. EllipseNet output exported to
                      this format). Columns: case, x0, y0, a, b, theta.
                      Pixels, image coordinates (x right, y down); theta in
                      radians is the angle of semi-axis a from the x axis.
  skull column in --masks-csv: an ellipse is fitted to that mask.

Check the overlays (--overlay-dir) before trusting the numbers: an angle
convention that differs from the one above swaps horizontal and vertical.
"""
import os
import csv
import argparse
from dataclasses import dataclass

import cv2
import numpy as np
import pydicom
from scipy.ndimage import binary_fill_holes, binary_dilation, label as nd_label
from skimage.morphology import skeletonize

STRUCTURES = ['cavum', 'cerebellum', 'cisterna_magna', 'nuchal_fold']
# Label values in the processed PNGs (class order in foetal_yago.py)
LABELS = {'cavum': 1, 'cerebellum': 2, 'cisterna_magna': 3, 'nuchal_fold': 4}
# XCF layer names (lowercased, after normalize_layer_dict)
XCF_LAYERS = {'cavum': 'cavum', 'cerebellum': 'cerebel',
              'cisterna_magna': 'cisterna magna', 'nuchal_fold': 'plec nucal'}

CLOSE_KERNEL = 7      # px, closes small gaps in outline masks
STEP_PX = 0.5         # sampling step along and between lines, in pixels


# ----------------------------------------------------------------- spacing
def mm_per_pixel(ds):
    """(sx, sy) in mm from a pydicom dataset, as segmentation.py does:
    PixelSpacing first (row, col) = (y, x), ultrasound regions as fallback."""
    if "PixelSpacing" in ds:
        return float(ds.PixelSpacing[1]), float(ds.PixelSpacing[0])
    if "SequenceOfUltrasoundRegions" in ds:
        for r in ds.SequenceOfUltrasoundRegions:
            if r.PhysicalUnitsXDirection == 3 and r.PhysicalUnitsYDirection == 3:  # cm
                return float(r.PhysicalDeltaX) * 10, float(r.PhysicalDeltaY) * 10
    raise ValueError("No pixel spacing in DICOM")


def read_dicom(path):
    ds = pydicom.dcmread(path)
    img = ds.pixel_array
    if img.ndim == 3:                      # RGB ultrasound, as in foetal_yago.py
        img = img.mean(axis=-1)
    return img, mm_per_pixel(ds)


# ----------------------------------------------------------------- ellipse
@dataclass
class Ellipse:
    """Pixels, image coordinates. Semi-axis a points along (cos theta, sin theta)."""
    x0: float
    y0: float
    a: float
    b: float
    theta: float


def fit_ellipse_to_mask(mask):
    """HC18-style fit: ellipse through the skeleton of a skull mask (OpenCV).
    Swap in Mariano's robust_fit_ellipse here if preferred (see notes)."""
    ys, xs = np.nonzero(skeletonize(mask > 0))
    if len(xs) < 5:
        raise ValueError("Skull mask too small to fit an ellipse")
    (cx, cy), (w, h), ang = cv2.fitEllipse(np.column_stack([xs, ys]).astype(np.float32))
    # OpenCV: axis of length w is rotated by ang degrees from x
    return Ellipse(cx, cy, w / 2, h / 2, np.deg2rad(ang))


def read_ellipse_csv(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r['case']] = Ellipse(*(float(r[k]) for k in ('x0', 'y0', 'a', 'b', 'theta')))
    return out


def ellipse_frame_mm(e, spacing):
    """Centre (mm) and unit vectors u (major axis, 'horizontal') and v
    ('vertical') in mm space. The pixel ellipse is mapped to mm and its axes
    recomputed, so this stays correct for anisotropic pixels."""
    sx, sy = spacing
    t = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    ca, sa = np.cos(e.theta), np.sin(e.theta)
    px = e.x0 + e.a * np.cos(t) * ca - e.b * np.sin(t) * sa
    py = e.y0 + e.a * np.cos(t) * sa + e.b * np.sin(t) * ca
    pts = np.column_stack([px * sx, py * sy])
    c = pts.mean(axis=0)
    w, vecs = np.linalg.eigh(np.cov((pts - c).T))
    u = vecs[:, np.argmax(w)]
    v = np.array([-u[1], u[0]])
    return np.array([e.x0 * sx, e.y0 * sy]), u, v


# ----------------------------------------------------------------- masks
def fill_mask(mask):
    """Binary mask from a filled or outline annotation: close small gaps,
    then fill holes (as in biometry.py / foetal_yago.py)."""
    m = (mask > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_KERNEL, CLOSE_KERNEL))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return binary_fill_holes(m)


# ----------------------------------------------------------------- line scans
@dataclass
class Segment:
    length_mm: float
    p0: tuple = None      # endpoints in pixels (x, y), for overlays
    p1: tuple = None


def _longest_runs(mask, spacing, origins, dirs, t_min, t_max, h, chunk=256):
    """For each line origin + t*dir (mm), the longest contiguous run of samples
    inside the mask. Returns the best Segment over all lines."""
    sx, sy = spacing
    H, W = mask.shape
    ts = np.arange(t_min, t_max + h, h)
    best = Segment(0.0)
    for i in range(0, len(origins), chunk):
        o = origins[i:i + chunk]
        d = dirs[i:i + chunk] if dirs.ndim == 2 else np.broadcast_to(dirs, o.shape)
        X = (o[:, None, 0] + ts[None] * d[:, None, 0]) / sx
        Y = (o[:, None, 1] + ts[None] * d[:, None, 1]) / sy
        xi, yi = np.rint(X).astype(int), np.rint(Y).astype(int)
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        inside = np.zeros(X.shape, bool)
        inside[ok] = mask[yi[ok], xi[ok]]
        # run length ending at each sample, vectorised over lines
        run = np.zeros(len(o), int)
        best_len = np.zeros(len(o), int)
        best_end = np.zeros(len(o), int)
        for j in range(inside.shape[1]):
            run = (run + 1) * inside[:, j]
            better = run > best_len
            best_len[better] = run[better]
            best_end[better] = j
        k = int(np.argmax(best_len))
        n = best_len[k]
        # boundaries taken half a step outside the first/last inside sample
        length = n * h
        if length > best.length_mm:
            j1, j0 = best_end[k], best_end[k] - n + 1
            t0, t1 = ts[j0] - h / 2, ts[j1] + h / 2
            p0 = (o[k] + t0 * d[k]) / (sx, sy)
            p1 = (o[k] + t1 * d[k]) / (sx, sy)
            best = Segment(float(length), tuple(p0), tuple(p1))
    return best


def longest_parallel(mask, spacing, direction):
    """Longest segment inside the mask along lines parallel to direction (mm)."""
    if not mask.any():
        return Segment(np.nan)
    sx, sy = spacing
    h = STEP_PX * min(sx, sy)
    ys, xs = np.nonzero(mask)
    P = np.column_stack([xs * sx, ys * sy])
    n = np.array([-direction[1], direction[0]])
    s, t = P @ n, P @ direction
    pad = max(sx, sy)
    offsets = np.arange(s.min() - pad, s.max() + pad + h, h)
    return _longest_runs(mask, spacing, offsets[:, None] * n, direction,
                         t.min() - pad, t.max() + pad, h)


def longest_on_axis(mask, spacing, centre, direction):
    """Longest piece of the mask cut by the single line through centre along
    direction (mm). NaN if the line misses the structure."""
    if not mask.any():
        return Segment(np.nan)
    sx, sy = spacing
    h = STEP_PX * min(sx, sy)
    ys, xs = np.nonzero(mask)
    t = (np.column_stack([xs * sx, ys * sy]) - centre) @ direction
    pad = max(sx, sy)
    seg = _longest_runs(mask, spacing, np.asarray(centre, float)[None], direction,
                        t.min() - pad, t.max() + pad, h)
    return seg if seg.length_mm > 0 else Segment(np.nan)


def longest_on_rays(mask, spacing, centre):
    """Longest piece of the mask cut by any ray starting at centre (mm)."""
    if not mask.any():
        return Segment(np.nan)
    sx, sy = spacing
    h = STEP_PX * min(sx, sy)
    ys, xs = np.nonzero(mask)
    r = np.hypot(xs * sx - centre[0], ys * sy - centre[1])
    r_max = r.max() + max(sx, sy)
    dphi = h / r_max                      # rays < half a pixel apart at the far end
    phi = np.arange(0, 2 * np.pi, dphi)
    dirs = np.column_stack([np.cos(phi), np.sin(phi)])
    origins = np.broadcast_to(centre, dirs.shape)
    seg = _longest_runs(mask, spacing, origins, dirs, 0.0, r_max, h)
    return seg if seg.length_mm > 0 else Segment(np.nan)


PN_MODE = 'sector'          # 'sector' (default), 'midline', 'median' or 'longest' (earlier definitions)
CM_MODE = 'sector'          # 'sector' (default) or 'axis' (cut along the midline, earlier definition)
SECTOR_DEG = 20.0           # half-angle of the sector of rays around the midline, degrees


def _runs_per_line(mask, spacing, origins, dirs, t_min, t_max, h, chunk=256):
    """For each line origin + t*dir (mm), its longest contiguous run inside the mask:
    lengths (mm) and end points (pixels), one per line (length 0 if it misses)."""
    sx, sy = spacing
    H, W = mask.shape
    ts = np.arange(t_min, t_max + h, h)
    lengths = np.zeros(len(origins))
    p0s = np.full((len(origins), 2), np.nan)
    p1s = np.full((len(origins), 2), np.nan)
    for i in range(0, len(origins), chunk):
        o = origins[i:i + chunk]
        d = dirs[i:i + chunk] if dirs.ndim == 2 else np.broadcast_to(dirs, o.shape)
        X = (o[:, None, 0] + ts[None] * d[:, None, 0]) / sx
        Y = (o[:, None, 1] + ts[None] * d[:, None, 1]) / sy
        xi, yi = np.rint(X).astype(int), np.rint(Y).astype(int)
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        inside = np.zeros(X.shape, bool)
        inside[ok] = mask[yi[ok], xi[ok]]
        run = np.zeros(len(o), int)
        best_len = np.zeros(len(o), int)
        best_end = np.zeros(len(o), int)
        for j in range(inside.shape[1]):
            run = (run + 1) * inside[:, j]
            better = run > best_len
            best_len[better] = run[better]
            best_end[better] = j
        hit = best_len > 0
        t0 = ts[np.clip(best_end - best_len + 1, 0, len(ts) - 1)] - h / 2
        t1 = ts[best_end] + h / 2
        lengths[i:i + len(o)] = best_len * h
        p0s[i:i + len(o)][hit] = ((o + t0[:, None] * d) / (sx, sy))[hit]
        p1s[i:i + len(o)][hit] = ((o + t1[:, None] * d) / (sx, sy))[hit]
    return lengths, p0s, p1s


def median_on_rays(mask, spacing, centre):
    """Median, over the rays from centre that cross the mask, of the longest piece
    each ray cuts (mm). The segment returned is the ray whose piece is closest to
    the median, for drawing."""
    if not mask.any():
        return Segment(np.nan)
    sx, sy = spacing
    h = STEP_PX * min(sx, sy)
    ys, xs = np.nonzero(mask)
    r = np.hypot(xs * sx - centre[0], ys * sy - centre[1])
    r_max = r.max() + max(sx, sy)
    dphi = h / r_max                      # same rays as longest_on_rays
    phi = np.arange(0, 2 * np.pi, dphi)
    dirs = np.column_stack([np.cos(phi), np.sin(phi)])
    origins = np.broadcast_to(centre, dirs.shape)
    lengths, p0s, p1s = _runs_per_line(mask, spacing, origins, dirs, 0.0, r_max, h)
    hit = lengths > 0
    if not hit.any():
        return Segment(np.nan)
    med = float(np.median(lengths[hit]))
    k = np.flatnonzero(hit)[np.argmin(np.abs(lengths[hit] - med))]
    return Segment(med, tuple(p0s[k]), tuple(p1s[k]))


def width_across_axis(mask, spacing, point, u, v):
    """Longest cut of the mask perpendicular to the axis (direction v, mm), among the
    positions where the axis line through point (direction u) lies inside the mask.
    Each cut is the stretch of mask that contains the axis point. NaN if the axis
    misses the mask."""
    if not mask.any():
        return Segment(np.nan)
    sx, sy = spacing
    h = STEP_PX * min(sx, sy)
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    P = np.column_stack([xs * sx, ys * sy]) - np.asarray(point, float)
    s_all, t_all = P @ u, P @ v
    pad = max(sx, sy)
    s = np.arange(s_all.min() - pad, s_all.max() + pad + h, h)
    n_neg = int(np.ceil(max(0.0, -t_all.min() + pad) / h))      # the grid always contains t = 0, the axis itself,
    n_pos = int(np.ceil(max(0.0, t_all.max() + pad) / h))       # even if the mask lies entirely on one side
    t = np.arange(-n_neg, n_pos + 1) * h
    j0 = n_neg
    X = (point[0] + s[:, None] * u[0] + t[None, :] * v[0]) / sx
    Y = (point[1] + s[:, None] * u[1] + t[None, :] * v[1]) / sy
    xi, yi = np.rint(X).astype(int), np.rint(Y).astype(int)
    ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    inside = np.zeros(X.shape, bool)
    inside[ok] = mask[yi[ok], xi[ok]]
    best, best_seg = 0, Segment(np.nan)
    for r in np.flatnonzero(inside[:, j0]):
        row = inside[r]
        out_left = np.flatnonzero(~row[:j0]); jl = out_left[-1] + 1 if out_left.size else 0
        out_right = np.flatnonzero(~row[j0:]); jr = j0 + out_right[0] - 1 if out_right.size else len(t) - 1
        n = jr - jl + 1
        if n > best:
            base = np.asarray(point, float) + s[r] * u
            p0 = (base + (t[jl] - h / 2) * v) / (sx, sy)
            p1 = (base + (t[jr] + h / 2) * v) / (sx, sy)
            best, best_seg = n, Segment(n * h, tuple(p0), tuple(p1))
    return best_seg


REGION = 'interior'         # CM and CSPV on the dark interior ('interior') or the whole outline ('mask')


def to_gray(image):
    g = np.asarray(image, float)
    return g.mean(axis=-1) if g.ndim == 3 else g


def dark_interior(mask, image, spacing, margin_mm=1.0, min_area_mm2=1.0):
    """Dark part of a structure: pixels of mask darker than an Otsu threshold
    computed on the image inside mask plus a margin_mm band around it. Bright holes
    smaller than min_area_mm2 are filled, and only the largest dark connected region
    (the fluid) is kept, so dark tissue elsewhere in the outline does not count.
    Returns (interior, threshold); the mask itself if there is no image or no contrast."""
    from skimage.filters import threshold_otsu
    if image is None or not mask.any():
        return mask, np.nan
    g = to_gray(image)
    r = max(1, int(round(margin_mm / min(spacing))))
    vals = g[binary_dilation(mask, iterations=r)]
    if np.ptp(vals) < 1e-6:
        return mask, np.nan
    thr = float(threshold_otsu(vals))
    dark = mask & (g < thr)
    min_px = max(1, int(round(min_area_mm2 / (spacing[0] * spacing[1]))))
    holes = binary_fill_holes(dark) & ~dark
    lab, n = nd_label(holes)
    if n:
        sizes = np.bincount(lab.ravel())
        dark |= np.isin(lab, np.flatnonzero(sizes < min_px)) & (lab > 0)
    dark &= mask
    lab, n = nd_label(dark)
    if n > 1:                      # the fluid is the largest dark region; drop dark tissue elsewhere in the outline
        sizes = np.bincount(lab.ravel()); sizes[0] = 0
        dark = lab == int(np.argmax(sizes))
    return dark, thr


def region(mask, image, spacing):
    """The part of the structure that CM and CSPV are measured on (see REGION)."""
    if REGION == 'interior' and image is not None:
        return dark_interior(mask, image, spacing)[0]
    return mask


def sector_direction(mask, spacing, centre, axis_dir):
    """The midline direction from centre that points towards the structure."""
    d0 = np.asarray(axis_dir, float) / np.linalg.norm(axis_dir)
    ys, xs = np.nonzero(mask)
    P = np.column_stack([xs * spacing[0], ys * spacing[1]]) - np.asarray(centre, float)
    return d0 if (P @ d0).mean() >= 0 else -d0


def median_in_sector(mask, spacing, centre, axis_dir, half_angle_deg=None):
    """Median, over the rays from centre within +-half_angle_deg of the midline
    (the midline direction pointing towards the structure is the middle ray), of
    the piece of the whole outline each ray cuts. The segment returned is the ray
    whose piece is closest to the median, for drawing. NaN if no ray hits it."""
    if not mask.any():
        return Segment(np.nan)
    half = np.deg2rad(SECTOR_DEG if half_angle_deg is None else half_angle_deg)
    sx, sy = spacing
    h = STEP_PX * min(sx, sy)
    centre = np.asarray(centre, float)
    d0 = sector_direction(mask, spacing, centre, axis_dir)
    ys, xs = np.nonzero(mask)
    r_max = np.hypot(xs * sx - centre[0], ys * sy - centre[1]).max() + max(sx, sy)
    dphi = h / r_max                                   # rays at most half a pixel apart at the far end
    n = int(np.ceil(half / dphi))
    phi = np.arctan2(d0[1], d0[0]) + np.linspace(-half, half, 2 * n + 1)   # odd count: the midline is the middle ray
    dirs = np.column_stack([np.cos(phi), np.sin(phi)])
    lengths, p0s, p1s = _runs_per_line(mask, spacing, np.broadcast_to(centre, dirs.shape), dirs, 0.0, r_max, h)
    hit = lengths > 0
    if not hit.any():
        return Segment(np.nan)
    med = float(np.median(lengths[hit]))
    k = np.flatnonzero(hit)[np.argmin(np.abs(lengths[hit] - med))]
    return Segment(med, tuple(p0s[k]), tuple(p1s[k]))


def cisterna_magna(mask, spacing, axis_point, axis_dir, ray_centre=None, image=None, mode=None):
    """CM with the definition chosen by mode (default CM_MODE): 'sector' is the median
    of the ray cuts of the whole outline within +-SECTOR_DEG of the midline; 'axis'
    cuts the structure (dark interior if REGION = 'interior') along the midline."""
    mode = mode or CM_MODE
    if mode == 'sector':
        return median_in_sector(mask, spacing, axis_point if ray_centre is None else ray_centre, axis_dir)
    if mode == 'axis':
        return longest_on_axis(region(mask, image, spacing), spacing, axis_point, axis_dir)
    raise ValueError('CM mode must be sector or axis, not %r' % mode)


def nuchal_fold(mask, spacing, axis_point, axis_dir, ray_centre=None, mode=None):
    """PN with the definition chosen by mode (default PN_MODE): 'sector' is the median
    of the ray cuts within +-SECTOR_DEG of the midline; 'midline' cuts the fold along
    the axis line; 'median' and 'longest' use rays from ray_centre in all directions."""
    mode = mode or PN_MODE
    if mode == 'sector':
        return median_in_sector(mask, spacing, axis_point if ray_centre is None else ray_centre, axis_dir)
    if mode == 'midline':
        return longest_on_axis(mask, spacing, axis_point, axis_dir)
    centre = axis_point if ray_centre is None else ray_centre
    if mode == 'longest':
        return longest_on_rays(mask, spacing, centre)
    if mode == 'median':
        return median_on_rays(mask, spacing, centre)
    raise ValueError('PN mode must be sector, midline, median or longest, not %r' % mode)


def measure(masks, spacing, ellipse, image=None):
    """All biometries for one case. masks: dict name -> bool array; image: the
    ultrasound image, used for the dark interior of CM and CSPV (see REGION)."""
    c, u, v = ellipse_frame_mm(ellipse, spacing)
    empty = np.zeros((1, 1), bool)
    get = lambda k: masks.get(k, empty)
    return {
        'DTC':  longest_parallel(get('cerebellum'), spacing, v),
        'CM':   cisterna_magna(get('cisterna_magna'), spacing, c, u, c, image),
        'PN':   nuchal_fold(get('nuchal_fold'), spacing, c, u, c),
        'CSPV': width_across_axis(region(get('cavum'), image, spacing), spacing, c, u, v),
    }


# ----------------------------------------------------------------- loaders
def load_processed(folder, case):
    label = cv2.imread(os.path.join(folder, case + '.png'), cv2.IMREAD_UNCHANGED)
    img, spacing = read_dicom(os.path.join(folder, case + '.dcm'))
    masks = {k: label == v for k, v in LABELS.items()}
    return img, spacing, masks, None


def load_xcf_case(xcf_folder, dicom_folder, case):
    from utils import load_xcf                       # fetal-brain repo
    from foetal_yago import normalize_layer_dict
    names, data = load_xcf(os.path.join(xcf_folder, case + '.xcf'))
    layers = normalize_layer_dict(
        {n.lower(): d for n, d in zip(names, data) if '.dcm' not in n})
    img, spacing = read_dicom(os.path.join(dicom_folder, case + '.dcm'))
    masks = {k: binary_fill_holes(np.array(layers[l])[..., -1] > 0)
             for k, l in XCF_LAYERS.items() if l in layers}
    from segmentation_agreement import apply_priority     # overlapping outlines: cerebellum, then CM, then nuchal fold
    return img, spacing, apply_priority(masks), None


def load_masks_row(row):
    img, spacing = read_dicom(row['dicom'])
    masks, skull = {}, None
    for k in STRUCTURES + ['skull']:
        if row.get(k):
            m = cv2.imread(row[k], cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise FileNotFoundError(row[k])
            if k == 'skull':
                skull = m > 0
            else:
                masks[k] = fill_mask(m)
    from segmentation_agreement import apply_priority     # overlapping outlines: cerebellum, then CM, then nuchal fold
    return img, spacing, apply_priority(masks), skull


# ----------------------------------------------------------------- overlay
COLOURS = {'DTC': (0, 200, 0), 'CM': (255, 160, 0), 'PN': (255, 0, 255),
           'CSPV': (0, 220, 255), 'CSPH': (0, 120, 255)}           # BGR
STRUCT_COLOURS = {'cerebellum': (0, 200, 0), 'cisterna_magna': (255, 160, 0),
                  'nuchal_fold': (255, 0, 255), 'cavum': (0, 200, 255)}
ELLIPSE_COLOUR = (0, 0, 255)


def _to_bgr(img):
    g = np.asarray(img, float)
    g = (255 * (g - g.min()) / max(np.ptp(g), 1)).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def _label(img, text, org, colour, scale, thick):
    """Text with a dark outline so it is readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def save_overlay(path, img, masks, ellipse, results, case=''):
    """Two panels side by side: image with the biometry lines only | image
    with the skull ellipse, its major axis and centre, the structure outlines
    and every biometry line with names and values."""
    left = _to_bgr(img)
    right = left.copy()
    plain = left.copy()
    H, W = left.shape[:2]
    t = max(1, int(round(min(H, W) / 400)))          # line thickness scales with image size
    scale = 0.5 * t + 0.2

    # structure outlines (thin), in the colour of the measurement they define
    for k, m in masks.items():
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(right, cnts, -1, STRUCT_COLOURS.get(k, (160, 160, 160)), t, cv2.LINE_AA)

    # skull ellipse, major axis ("horizontal") and centre
    e = ellipse
    c = np.array([e.x0, e.y0])
    cv2.ellipse(right, (int(round(e.x0)), int(round(e.y0))), (int(round(e.a)), int(round(e.b))),
                np.rad2deg(e.theta), 0, 360, ELLIPSE_COLOUR, 2 * t, cv2.LINE_AA)
    if abs(e.a) >= abs(e.b):
        ax = np.array([np.cos(e.theta), np.sin(e.theta)]) * abs(e.a)
    else:
        ax = np.array([-np.sin(e.theta), np.cos(e.theta)]) * abs(e.b)
    cv2.line(right, tuple(np.rint(c - ax).astype(int)), tuple(np.rint(c + ax).astype(int)),
             ELLIPSE_COLOUR, t, cv2.LINE_AA)
    cv2.circle(right, tuple(np.rint(c).astype(int)), 3 * t, ELLIPSE_COLOUR, -1, cv2.LINE_AA)

    # biometry lines with end dots and a short label next to each line
    used = []                                         # label boxes already placed
    for k, sgm in results.items():
        if sgm.p0 is None:
            continue
        p0, p1 = np.rint(sgm.p0).astype(int), np.rint(sgm.p1).astype(int)
        cv2.line(right, tuple(p0), tuple(p1), COLOURS[k], 2 * t, cv2.LINE_AA)
        cv2.line(plain, tuple(p0), tuple(p1), COLOURS[k], 2 * t, cv2.LINE_AA)
        for p in (p0, p1):
            cv2.circle(right, tuple(p), 2 * t + 1, COLOURS[k], -1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(k, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
        x, y = int(max(p0[0], p1[0]) + 6 * t), int(min(p0[1], p1[1]) + th)
        while any(abs(x - ux) < max(tw, uw) and abs(y - uy) < th + 4 for ux, uy, uw in used):
            y += th + 6                               # move down until it does not overlap
        x, y = min(x, W - tw - 2), min(max(y, th + 2), H - 2)
        used.append((x, y, tw))
        _label(right, k, (x, y), COLOURS[k], scale, t)

    # legend
    y = int(30 * scale + 10)
    _label(right, 'skull ellipse (major axis = horizontal)', (10, y), ELLIPSE_COLOUR, scale, t)
    for k, sgm in results.items():
        y += int(32 * scale + 8)
        val = 'n/a' if not np.isfinite(sgm.length_mm) else '{:.2f} mm'.format(sgm.length_mm)
        _label(right, '{:<5} {}'.format(k, val), (10, y), COLOURS[k], scale, t)
    if case:
        _label(plain, str(case), (10, int(30 * scale + 10)), (255, 255, 255), scale, t)

    gap = np.full((H, 8 * t, 3), 255, np.uint8)
    cv2.imwrite(path, np.hstack([plain, gap, right]))


# ----------------------------------------------------------------- main
def run_case(case, img, spacing, masks, skull, ellipses, overlay_dir):
    for k, m in masks.items():
        if m.shape != img.shape[:2]:
            raise ValueError(f"{case}: {k} mask {m.shape} != DICOM {img.shape[:2]}")
    if case in ellipses:
        e = ellipses[case]
    elif skull is not None:
        e = fit_ellipse_to_mask(skull)
    else:
        raise ValueError(f"{case}: no skull ellipse (give --ellipse-csv or a skull mask)")
    res = measure(masks, spacing, e, img)
    if overlay_dir:
        os.makedirs(overlay_dir, exist_ok=True)
        save_overlay(os.path.join(overlay_dir, case + '_biometry.png'), img, masks, e, res, case)
    row = {'case': case, 'sx_mm': spacing[0], 'sy_mm': spacing[1],
           'ellipse_x0': e.x0, 'ellipse_y0': e.y0, 'ellipse_a': e.a,
           'ellipse_b': e.b, 'ellipse_theta': e.theta}
    row.update({k: s.length_mm for k, s in res.items()})
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--processed')
    src.add_argument('--xcf')
    src.add_argument('--masks-csv')
    p.add_argument('--dicom', help='DICOM folder (with --xcf)')
    p.add_argument('--ellipse-csv')
    p.add_argument('--out', default='biometry_results.csv')
    p.add_argument('--overlay-dir')
    args = p.parse_args()

    ellipses = read_ellipse_csv(args.ellipse_csv) if args.ellipse_csv else {}

    if args.processed:
        cases = sorted(f[:-4] for f in os.listdir(args.processed) if f.endswith('.png'))
        jobs = [(c, lambda c=c: load_processed(args.processed, c)) for c in cases]
    elif args.xcf:
        if not args.dicom:
            p.error('--xcf needs --dicom')
        cases = sorted(f[:-4] for f in os.listdir(args.xcf) if f.endswith('.xcf'))
        jobs = [(c, lambda c=c: load_xcf_case(args.xcf, args.dicom, c)) for c in cases]
    else:
        with open(args.masks_csv) as f:
            rows = list(csv.DictReader(f))
        jobs = [(r['case'], lambda r=r: load_masks_row(r)) for r in rows]

    results = []
    for case, load in jobs:
        try:
            results.append(run_case(case, *load(), ellipses, args.overlay_dir))
            print(case, {k: round(results[-1][k], 2) for k in ('DTC', 'CM', 'PN', 'CSPV')})
        except Exception as ex:                     # report and keep going
            print('ERROR', case, ':', ex)
            results.append({'case': case, 'error': str(ex)})

    keys = []
    for r in results:
        keys += [k for k in r if k not in keys]
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(results)
    print('Saved', args.out)


if __name__ == '__main__':
    main()
