"""형광만으로 나누기(이전 방식 v3.1) — Cellpose가 놓친 칼세인 물체를 보충하는 데 쓴다.
작업 배율: 가로 1368 px(원본 5472 기준 0.25).
녹색 채널 → 배경(10 백분위) 빼기 → 잡음 기준 문턱 → 밝기 + 거리 변환 봉우리로 분할 → 작고 어두운 조각은 붙은 세포에 합침.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import disk, h_maxima
from skimage.segmentation import watershed

WORK_W = 1368


def _background(g):
    h = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    bgh = ndi.percentile_filter(h, 10, size=31)
    return cv2.GaussianBlur(cv2.resize(bgh, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR), (0, 0), 8)


def _segment(fl, k=8.0, sig=2.0, alpha=1.0, mind=5, h_rel=0.08, min_area=40):
    s = WORK_W / fl.shape[1]
    g = cv2.resize(fl[..., 1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32)
    f = g - _background(g)
    r = f - cv2.GaussianBlur(f, (0, 0), 1.5)
    sn = 1.4826 * np.median(np.abs(r - np.median(r)))
    fs = cv2.GaussianBlur(f, (0, 0), 1.5)
    T = max(k * sn, 4.0)
    fg = ndi.binary_fill_holes(ndi.binary_opening(fs > T, structure=disk(1)))
    fg = ndi.binary_opening(fg, structure=disk(2)) | (fg & (fs > 3 * T))
    si = cv2.GaussianBlur(f, (0, 0), sig)
    dt = ndi.distance_transform_edt(fg)
    p95 = np.percentile(si[fg], 95) if fg.any() else 1.0
    m = np.clip(si / p95, 0, 1) + alpha * np.clip(dt / 12.0, 0, 1)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)
    hm = h_maxima(m, h_rel)
    mk = ndi.label(hm & fg)[0]
    if mk.max() > 0:
        cs = np.array(ndi.center_of_mass(hm, mk, range(1, mk.max() + 1)))
        keep = np.ones(len(cs), bool)
        order = np.argsort(-np.array(ndi.maximum(m, mk, range(1, mk.max() + 1))))
        for a_i in order:
            if not keep[a_i]:
                continue
            d = np.hypot(cs[:, 0] - cs[a_i, 0], cs[:, 1] - cs[a_i, 1])
            close = (d < mind) & keep
            close[a_i] = False
            keep[close] = False
        mk2 = np.zeros_like(mk)
        for new, old in enumerate(np.where(keep)[0] + 1, 1):
            mk2[mk == old] = new
        mk = mk2
    lab = watershed(-m, mk, mask=fg)
    ids = np.arange(1, lab.max() + 1)
    area = ndi.sum(np.ones_like(f), lab, ids)
    keep_ids = ids[area >= min_area]
    out = np.zeros_like(lab)
    for new, old in enumerate(keep_ids, 1):
        out[lab == old] = new
    return out, f


def _merge_fragments(lab, f, frac_area=0.35, frac_peak=0.6):
    lab = lab.copy()
    for _ in range(2):
        ids = np.arange(1, lab.max() + 1)
        if len(ids) == 0:
            break
        area = ndi.sum(np.ones_like(f), lab, ids)
        peak = ndi.maximum(f, lab, ids)
        med = np.median(area[area > 0]) if (area > 0).any() else 1
        changed = False
        for i in ids[np.argsort(area)]:
            if area[i - 1] <= 0 or area[i - 1] >= frac_area * med:
                continue
            ring = ndi.binary_dilation(lab == i, iterations=2) & (lab != i) & (lab > 0)
            if not ring.any():
                continue
            nb, cnt = np.unique(lab[ring], return_counts=True)
            j = nb[np.argmax(cnt)]
            if area[j - 1] > area[i - 1] and peak[i - 1] < frac_peak * peak[j - 1]:
                lab[lab == i] = j
                area[j - 1] += area[i - 1]
                area[i - 1] = 0
                changed = True
        if not changed:
            break
    u = np.unique(lab)
    u = u[u > 0]
    out = np.zeros_like(lab)
    for new, old in enumerate(u, 1):
        out[lab == old] = new
    return out


def fl_labels(fl: np.ndarray) -> np.ndarray:
    """FL 원본(BGR) → 가로 1368 px 세포 번호 지도."""
    lab, f = _segment(fl)
    return _merge_fragments(lab, f)
