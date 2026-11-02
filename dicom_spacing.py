import sys
import numpy as np
import pydicom

# PhysicalUnitsXDirection / YDirection のコード: 3 = cm
UNIT_CM = 3


def mm_per_pixel(dcm_path, x=None, y=None):
    """
    DICOMから1ピクセルあたりの大きさ (mm) を (sx, sy) で返す。
    segmentation.py と同じく PixelSpacing (0028,0030) を優先し、
    無ければ超音波領域 (0018,6011) を使う。
    x, y を渡すと、その点を含む超音波領域の値を使う（B-modeとDopplerが混在する場合など）。
    見つからなければ None。
    """
    ds = pydicom.dcmread(dcm_path, stop_before_pixels=True)

    # PixelSpacing は mm 単位で (行間隔, 列間隔) = (y, x) の順
    if "PixelSpacing" in ds:
        return float(ds.PixelSpacing[1]), float(ds.PixelSpacing[0])

    if "SequenceOfUltrasoundRegions" in ds:
        for r in ds.SequenceOfUltrasoundRegions:
            if r.PhysicalUnitsXDirection != UNIT_CM or r.PhysicalUnitsYDirection != UNIT_CM:
                continue
            inside = x is None or (r.RegionLocationMinX0 <= x <= r.RegionLocationMaxX1 and
                                   r.RegionLocationMinY0 <= y <= r.RegionLocationMaxY1)
            if inside:
                return float(r.PhysicalDeltaX) * 10, float(r.PhysicalDeltaY) * 10

    return None


def image_size(dcm_path):
    # マスクの解像度と一致しているか確認するため (幅, 高さ) を返す
    ds = pydicom.dcmread(dcm_path, stop_before_pixels=True)
    return int(ds.Columns), int(ds.Rows)


def tcd_mm(pair, sx, sy):
    # 弦の端点からmmでの長さを計算する（sx と sy が異なる場合にも対応）
    d = np.asarray(pair[1], dtype=float) - np.asarray(pair[0], dtype=float)
    return float(np.hypot(d[0] * sx, d[1] * sy))


if __name__ == "__main__":
    # 使い方: python dicom_spacing.py file.dcm
    path = sys.argv[1]
    print("image size (w, h):", image_size(path))
    print("mm per pixel (x, y):", mm_per_pixel(path))
