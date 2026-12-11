"""분할 결과 합치기 · 칼세인 판정 · 홈 가장자리 띠 (작업 배율 MS 기준).

세포 출처(src)
  cellpose : Cellpose [FL, BF] 주 분할
  fl_supp  : Cellpose가 놓친 칼세인 물체(형광만 분할에서) — 이미 센 세포와 떨어져 있거나,
             붙어 있어도 자기 밝기 봉우리가 그 세포에서 충분히 떨어져 있고 밝을 때만.
             형광만 분할 물체 안에 Cellpose 형광만 세포가 둘 이상이면 그 세포들로 나눠 조각마다 판단한다(붙은 덩어리, split_cellpose_fl).
             더할지 · 판정이 끝난 뒤 테두리 · 중심 · 넓이만 자기 봉우리의 [supplement] trim 배 이상으로 줄인다(번짐 빼기)
  bf_only  : BF 단독 Cellpose가 찾은 세포 중 칼세인이 없고 다른 세포와 떨어진 것(참고)
분류(cls)
  bright = 칼세인 밝음(셈) · weak = 칼세인 약함(그 사진 칼세인 세포 세기 중앙값의 40 % 미만)
  neg = BF에만(칼세인이 기준의 18 % 미만 — BF 단독 후보, 또는 주 분할이 찾았지만 칼세인 없는 물체)
edge = 중심이 홈 가장자리 띠(BF의 길고 곧은 밝은 선 ± 띠) 안 → 따로 표시. 그 사진 벽 주 방향에서 어긋난 선(늘어선 세포 · 긁힌 자국)은 띠로 쓰지 않는다
"""
import cv2
import numpy as np
from scipy import ndimage as ndi

from .imaging import background


def wall_lines(segs, max_dev):
    """홈 벽 선만 남긴다. 벽 방향 = 같은 방향(±2°, 가로 · 세로는 90° 주기로 한 방향) 선 길이가 가장 많은 쪽.
    거기서 max_dev°보다 어긋난 선(늘어선 세포 · 찌꺼기, 긁힌 자국)은 뺀다 — 카메라가 돌아가도 벽끼리는 같은 방향이다."""
    if not segs:
        return []
    a = [np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 90 for x1, y1, x2, y2 in segs]
    n = [np.hypot(x2 - x1, y2 - y1) for x1, y1, x2, y2 in segs]

    def off(p, q):
        d = abs(p - q) % 90
        return min(d, 90 - d)

    main = max(a, key=lambda p: sum(L for q, L in zip(a, n) if off(p, q) <= 2))
    return [s for s, p in zip(segs, a) if off(p, main) <= max_dev]


def edge_band(bs: np.ndarray, scale: float, band_full: float, max_dev: float):
    hp = bs - cv2.GaussianBlur(bs, (0, 0), 25 * scale / 0.5)
    sd = 1.4826 * np.median(np.abs(hp - np.median(hp))) + 1e-6
    bn = hp / sd
    R = np.maximum(0, cv2.GaussianBlur(bn, (0, 0), 1.0) - cv2.GaussianBlur(bn, (0, 0), 3.0))
    Rs = cv2.GaussianBlur(R, (0, 0), 1.2)
    H, W = Rs.shape
    bw = (Rs > np.percentile(Rs, 96.0)).astype(np.uint8) * 255
    lines = cv2.HoughLinesP(bw, 1, np.pi / 360, threshold=int(200 * scale / 0.3),
                            minLineLength=int(0.45 * min(H, W)), maxLineGap=int(150 * scale / 0.3))
    m = np.zeros((H, W), np.uint8)
    band = max(2, int(band_full * scale))
    cand = []
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4).tolist():
            a = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
            if min(a, 180 - a) <= 12 or abs(a - 90) <= 12:  # 홈 벽은 사진 축과 거의 나란함
                cand.append((x1, y1, x2, y2))
    segs = []
    for x1, y1, x2, y2 in wall_lines(cand, max_dev):
        cv2.line(m, (x1, y1), (x2, y2), 255, 2 * band + 1)
        segs.append([int(x1 / scale), int(y1 / scale), int(x2 / scale), int(y2 / scale)])
    return m > 0, segs


def _peaks(lab, fs):
    out = {}
    for i in np.unique(lab):
        if i == 0:
            continue
        v = fs[lab == i]
        if v.size:
            out[int(i)] = float(np.percentile(v, 95))
    return out


def combine(g: np.ndarray, bs: np.ndarray, M: np.ndarray, B: np.ndarray, L31: np.ndarray, cfg: dict, C: np.ndarray | None = None):
    """g: FL 녹색(MS) · bs: BF(MS, FL 좌표) · M: Cellpose [FL,BF] 번호 지도 · B: BF 단독 번호 지도 · L31: 형광만 번호 지도(MS로 맞춘 것)
    · C: Cellpose 형광만 번호 지도(있으면 보충 전에 L31 물체를 그 세포들로 나눈다 — 붙은 덩어리)."""
    MS = cfg["segment"]["scale"]
    c = cfg["classify"]
    sp = cfg["supplement"]
    band, segs = edge_band(bs, MS, c["edge_band_full_px"], c["edge_line_max_dev_deg"])
    f = g - background(g)
    fs = cv2.GaussianBlur(f, (0, 0), 1.2)
    min_area = np.pi * (c["min_diameter_full_px"] * MS / 2) ** 2
    pk = _peaks(M, fs)
    areas = dict(zip(*np.unique(M, return_counts=True)))
    good = np.array([pk[i] for i in pk if areas.get(i, 0) >= min_area])
    if len(good) > 4:
        ref = float(np.percentile(good[good > np.percentile(good, 50)], 90))
    else:
        ref = float(good.max()) if len(good) else 1.0
    lab = np.zeros(M.shape, np.int32)
    cells = []

    def add(mask, src):
        a = int(mask.sum())
        if a < min_area:
            return
        r = float(np.percentile(fs[mask], 95) / ref)
        cy, cx = ndi.center_of_mass(mask)
        n = len(cells) + 1
        lab[mask] = n
        cells.append(dict(id=n, cy_full=round(cy / MS, 1), cx_full=round(cx / MS, 1), area_full_px=int(a / MS ** 2),
                          peak_rel=round(r, 3), cls="neg" if r < c["neg_frac_of_ref"] else "bright",
                          edge=bool(band[int(round(cy)), int(round(cx))]), src=src))

    for i in sorted(pk):
        add(M == i, "cellpose")

    med_r = float(np.median([x["peak_rel"] for x in cells])) if cells else 1.0
    dist_to_cell = ndi.distance_transform_edt(lab == 0)
    fsm = cv2.GaussianBlur(fs, (0, 0), 1.5)
    aC = np.bincount(C.ravel()) if C is not None else None
    for j in np.unique(L31):
        if j == 0:
            continue
        parts = [L31 == j]
        if C is not None:  # 형광만 분할이 붙은 세포들을 한 물체로 그렸으면: 안에 (절반 이상 들어온) Cellpose 형광만 세포가 둘 이상일 때 그 세포들로 나눈다
            ks, n = np.unique(C[parts[0]], return_counts=True)
            ks = [k for k, v in zip(ks, n) if k and v >= 0.5 * aC[k] and v >= min_area]
            if len(ks) >= 2:
                parts = [parts[0] & (C == k) for k in ks]
        for mj in parts:  # 나눈 조각마다 지금과 같은 보충 규칙
            if (lab[mj] > 0).mean() > sp["overlap_max"]:
                continue
            near = ndi.binary_dilation(mj, iterations=sp["isolation_px"]) & (lab > 0)
            mj2 = mj & (lab == 0)
            if not mj2.any():
                continue
            r = float(np.percentile(fs[mj2], 95) / ref)
            if near.any():
                ys, xs = np.nonzero(mj2)
                k = int(np.argmax(fsm[ys, xs]))
                if dist_to_cell[ys[k], xs[k]] < sp["adjacent_core_px"] or r < sp["adjacent_min_frac_of_median"] * med_r:
                    continue
            if r >= c["neg_frac_of_ref"]:
                add(mj2, "fl_supp")

    for j in np.unique(B):
        if j == 0:
            continue
        mj = B == j
        if (lab[mj] > 0).mean() > sp["overlap_max"]:
            continue
        if (ndi.binary_dilation(mj, iterations=sp["isolation_px"]) & (lab > 0)).any():
            continue
        mj = mj & (lab == 0)
        if not mj.any():
            continue
        r = float(np.percentile(fs[mj], 95) / ref)
        if r < c["neg_frac_of_ref"]:
            add(mj, "bf_only")

    # 칼세인 없는 것(neg: BF 단독 후보 · 주 분할의 칼세인 없는 물체)은 밝음/약함 판정에서 뺀다
    rs = [x["peak_rel"] for x in cells if x["cls"] != "neg"]
    if rs:
        thr = c["weak_frac_of_median"] * float(np.median(rs))
        for x in cells:
            if x["cls"] != "neg":
                x["cls"] = "bright" if x["peak_rel"] >= thr else "weak"

    # 보충 세포는 형광만 분할이 둘레 번짐까지 넓게 그린다 → 그린 테두리 · 중심 · 넓이만 자기 봉우리의 t배 이상으로(개수 · 세기는 그대로)
    t = sp.get("trim", 0.0)
    if t:
        boxes = ndi.find_objects(lab)
        for x in [x for x in cells if x["src"] == "fl_supp"]:
            sl = boxes[x["id"] - 1]
            m = lab[sl] == x["id"]
            mx = fs[sl][m].max()
            if mx <= 0:
                continue
            keep = m & (fs[sl] >= t * mx)
            lab[sl][m & ~keep] = 0
            cy, cx = ndi.center_of_mass(keep)
            cy, cx = cy + sl[0].start, cx + sl[1].start
            x.update(cy_full=round(cy / MS, 1), cx_full=round(cx / MS, 1), area_full_px=int(keep.sum() / MS ** 2),
                     edge=bool(band[int(round(cy)), int(round(cx))]))
    return lab, cells, band, segs


def counts(cells) -> dict:
    out = dict(bright=0, weak=0, neg=0, edge=0)
    for x in cells:
        out["edge" if x["edge"] else x["cls"]] += 1
    return out


def qc(r: dict, cfg: dict) -> list[str]:
    """이 사진의 개수를 그대로 믿기 어려운 신호 — 경고만 하고 개수는 바꾸지 않는다. r = process_pair 결과."""
    q = cfg["qc"]
    out = []
    if r["corr"][1] < q["min_register_corr"]:
        out.append(f"정렬 의심(BF↔FL 상관 {r['corr'][1]:.2f})")
    live = [c for c in r["cells"] if c["cls"] != "neg"]
    frac = sum(c["src"] == "fl_supp" for c in live) / max(1, len(live))
    if frac >= q["max_supp_frac"]:
        out.append(f"보충 비율 {frac:.0%}(주 분할이 많이 놓침)")
    n_ref = sum(c["src"] == "cellpose" and c["cls"] != "neg" for c in r["cells"])
    if n_ref < q["min_ref_cells"]:
        out.append(f"칼세인 기준 세포 {n_ref}개(세기 판정 불안정)")
    if r["sat_pct"] > q["max_sat_pct"]:
        out.append(f"형광 포화 {r['sat_pct']}%(세기 판정 흔들림)")
    return out
