"""Self-test of fetal_biometry.measure on synthetic shapes with known sizes.
Exits with an error if any measurement is off by more than 0.3 mm."""
import sys
import numpy as np
from fetal_biometry import Ellipse, measure, ellipse_frame_mm

EXPECTED = dict(DTC=30.0, CM=3.0, PN=5.0, CSPV=4.0)


def case(sx, sy, ang_deg, cm_offset=0.0):
    H, W = 600, 800
    e = Ellipse(400, 300, 250, 180, np.deg2rad(ang_deg))
    c, u, v = ellipse_frame_mm(e, (sx, sy))
    yy, xx = np.mgrid[0:H, 0:W]
    P = np.stack([xx * sx - c[0], yy * sy - c[1]], -1)
    U, V = P @ u, P @ v
    m = {'cerebellum': ((U + 10) / 8) ** 2 + ((V - 4) / 15) ** 2 <= 1,
         'cavum': ((abs(U - 12) <= 3) & (abs(V) <= 2)) | ((abs(U - 12) <= 5) & (V >= 1.5) & (V <= 2)),
         'cisterna_magna': (abs(U + 22) <= 1.5) & (abs(V - cm_offset) <= 5)}
    R, A = np.hypot(U, V), np.degrees(np.arctan2(V, -U))
    m['nuchal_fold'] = (R >= 30) & (R <= 35) & (abs(A) <= 20)
    return {k: s.length_mm for k, s in measure(m, (sx, sy), e).items()}


ok = True
for sx, sy, ang in [(0.1, 0.1, 0), (0.1, 0.1, 25), (0.12, 0.1, -40)]:
    r = case(sx, sy, ang)
    bad = {k: round(r[k], 2) for k in EXPECTED if not abs(r[k] - EXPECTED[k]) <= 0.3}
    print('spacing ({}, {}), rotation {:+d} deg:'.format(sx, sy, ang),
          ', '.join('{} {:.2f}'.format(k, r[k]) for k in EXPECTED), '-> OK' if not bad else '-> WRONG %s' % bad)
    ok &= not bad
r = case(0.1, 0.1, 25, cm_offset=8)
print('cisterna magna 8 mm off the midline, partly inside the +-10 deg sector -> CM is %.2f (expected about 3.0)' % r['CM'])
ok &= abs(r['CM'] - 3.0) <= 0.3
r = case(0.1, 0.1, 25, cm_offset=15)
print('cisterna magna 15 mm off the midline, outside the sector -> CM is', r['CM'], '(expected nan)')
ok &= bool(np.isnan(r['CM']))
# crescent-shaped structures around the skull centre with a thick oblique end: the median must not follow the end
H, W = 600, 800
e = Ellipse(400, 300, 250, 180, np.deg2rad(10))
c, u, v = ellipse_frame_mm(e, (0.1, 0.1))
yy, xx = np.mgrid[0:H, 0:W]
P = np.stack([xx * 0.1 - c[0], yy * 0.1 - c[1]], -1)
U, V = P @ u, P @ v
R, A = np.hypot(U, V), np.degrees(np.arctan2(V, -U))
cm = ((R >= 20) & (R <= 23) & (abs(A) <= 45)) | ((R >= 20) & (R <= 27) & (A > 15) & (A <= 45))
nf = ((R >= 30) & (R <= 35) & (abs(A) <= 40)) | ((R >= 30) & (R <= 40) & (A < -16) & (A >= -40))
r = measure({'cisterna_magna': cm, 'nuchal_fold': nf}, (0.1, 0.1), e)
print('crescents with a thick end: CM %.2f (expected 3.0), PN %.2f (expected 5.0)' % (r['CM'].length_mm, r['PN'].length_mm))
ok &= abs(r['CM'].length_mm - 3.0) <= 0.3 and abs(r['PN'].length_mm - 5.0) <= 0.3
# a cavum that the midline misses, entirely on either side of it: CSPV must be nan, not an error
for sign in (+1, -1):
    for dist in (3.0, 8.0):
        H, W = 600, 800
        e = Ellipse(400, 300, 250, 180, 0.0)
        c, u, v = ellipse_frame_mm(e, (0.1, 0.1))
        yy, xx = np.mgrid[0:H, 0:W]
        P = np.stack([xx * 0.1 - c[0], yy * 0.1 - c[1]], -1)
        U, V = P @ u, P @ v
        cav = (abs(U - 12) <= 3) & (abs(V - sign * dist) <= 2)
        r = measure({'cavum': cav}, (0.1, 0.1), e)['CSPV'].length_mm
        print('cavum %s mm to the %s of the midline -> CSPV is %s (expected nan)' % (dist, 'positive side' if sign > 0 else 'negative side', r))
        ok &= bool(np.isnan(r))
print('SELF-TEST PASSED' if ok else 'SELF-TEST FAILED')
sys.exit(0 if ok else 1)
