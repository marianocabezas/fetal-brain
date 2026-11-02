"""Self-test of fetal_biometry.measure on synthetic shapes with known sizes.
Exits with an error if any measurement is off by more than 0.3 mm."""
import sys
import numpy as np
from fetal_biometry import Ellipse, measure, ellipse_frame_mm

EXPECTED = dict(DTC=30.0, CM=3.0, PN=5.0, CSPV=4.0, CSPH=6.0)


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
print('cisterna magna off the axis -> CM is', r['CM'], '(expected nan)')
ok &= np.isnan(r['CM'])
print('SELF-TEST PASSED' if ok else 'SELF-TEST FAILED')
sys.exit(0 if ok else 1)
