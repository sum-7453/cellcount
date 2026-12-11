"""단위 검사(사진 없이 몇 초): 칼세인 판정 규칙 · QC 경고.
작은 가짜 사진으로 확인한다.
실행(이 폴더에서): python tests/test_combine.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cellcount.combine import combine, qc  # noqa: E402
from cellcount.config import load_config  # noqa: E402

CFG = load_config()


def disk(shape, cy, cx, r):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def test_calcein_negative_cellpose_cell_is_neg():
    """주 분할(Cellpose)이 찾았어도 칼세인이 없으면 '약함'이 아니라 'BF에만'(neg)이어야 한다."""
    shape = (200, 300)
    g = np.full(shape, 20, np.float32)  # 형광 배경
    M = np.zeros(shape, np.int32)
    for i, (cy, cx, v) in enumerate([(40, 40, 150), (40, 120, 170), (40, 200, 190), (120, 40, 210), (120, 120, 230)], 1):
        m = disk(shape, cy, cx, 9)
        M[m], g[m] = i, v
    M[disk(shape, 120, 220, 9)] = 6  # 칼세인 없음: 형광은 배경 그대로
    z = np.zeros(shape, np.int32)
    _, cells, _, _ = combine(g, np.zeros(shape, np.float32), M, z, z, CFG)
    cls = {c["id"]: c["cls"] for c in cells}
    assert len(cells) == 6, cls
    assert cls[6] == "neg", f"칼세인 없는 6번이 {cls[6]}"
    assert all(cls[i] == "bright" for i in range(1, 6)), cls


def test_supplement_trim_shrinks_outline_keeps_count_and_peak():
    """보충 세포 테두리를 자기 밝기 봉우리의 30 % 이상으로 줄여도 개수 · 칼세인 세기는 그대로, 넓이 · 중심만 밝은 몸통으로."""
    import copy
    shape = (200, 300)
    g = np.full(shape, 20, np.float32)
    M = np.zeros(shape, np.int32)
    for i, (cy, cx, v) in enumerate([(40, 40, 150), (40, 120, 170), (40, 200, 190), (120, 40, 210), (120, 120, 230)], 1):
        m = disk(shape, cy, cx, 9)
        M[m], g[m] = i, v
    halo, core = disk(shape, 150, 245, 20), disk(shape, 150, 230, 6)  # 오른쪽으로 번진 띠 + 밝은 몸통 = 형광만 분할 물체 하나
    g[halo], g[core] = 50, 220
    L31 = np.zeros(shape, np.int32)
    L31[halo | core] = 1
    z = np.zeros(shape, np.int32)
    out = {}
    for t in (0.0, 0.3):
        cfg = copy.deepcopy(CFG)
        cfg["supplement"]["trim"] = t
        lab, cells, _, _ = combine(g, np.zeros(shape, np.float32), M, z, L31, cfg)
        out[t] = (lab, cells, next(c for c in cells if c["src"] == "fl_supp"))
    MS = CFG["segment"]["scale"]
    (lab0, cells0, s0), (lab3, cells3, s3) = out[0.0], out[0.3]
    assert len(cells0) == len(cells3) == 6, (len(cells0), len(cells3))
    assert s3["peak_rel"] == s0["peak_rel"] and s3["cls"] == s0["cls"], (s0, s3)
    assert s3["area_full_px"] < 0.25 * s0["area_full_px"], (s0["area_full_px"], s3["area_full_px"])
    assert abs(s3["cx_full"] * MS - 230) < 1.5 and abs(s0["cx_full"] * MS - 230) > 10, (s0["cx_full"] * MS, s3["cx_full"] * MS)
    assert abs((lab3 == s3["id"]).sum() - s3["area_full_px"] * MS ** 2) < 1  # 그린 테두리(번호 지도)도 줄어 있음
    assert all((lab3 == c["id"]).sum() == (lab0 == c["id"]).sum() for c in cells3 if c["src"] != "fl_supp")


def test_supplement_split_by_cellpose_fl():
    """형광만 분할이 맞닿은 두 세포를 물체 하나로 그렸을 때: Cellpose 형광만이 둘로 보면 보충 둘, 하나로 보거나 없으면 지금처럼 하나."""
    shape = (200, 300)
    g = np.full(shape, 20, np.float32)
    M = np.zeros(shape, np.int32)
    for i, (cy, cx, v) in enumerate([(40, 40, 150), (40, 120, 170), (40, 200, 190), (120, 40, 210), (120, 120, 230)], 1):
        m = disk(shape, cy, cx, 9)
        M[m], g[m] = i, v
    a, b = disk(shape, 150, 232, 8), disk(shape, 150, 248, 8)  # 맞닿은 두 세포
    g[a | b] = 220
    L31 = np.zeros(shape, np.int32)
    L31[a | b] = 1  # 형광만 분할: 물체 하나
    C2 = np.zeros(shape, np.int32)
    C2[a], C2[b & ~a] = 1, 2  # Cellpose 형광만: 둘
    C1 = (a | b).astype(np.int32)  # Cellpose 형광만: 하나
    z = np.zeros(shape, np.int32)
    bs = np.zeros(shape, np.float32)

    def n_supp(C):
        return sum(c["src"] == "fl_supp" for c in combine(g, bs, M, z, L31, CFG, C)[1])

    assert n_supp(None) == 1 and n_supp(C1) == 1, (n_supp(None), n_supp(C1))
    assert n_supp(C2) == 2, n_supp(C2)


def test_fl_mask_save_load_roundtrip():
    """Cellpose 형광만 마스크(_fl.png)를 저장 · 다시 읽기. 기존 두 마스크 읽기(bffl · bf)는 그대로."""
    import tempfile
    from cellcount.segment import load_masks, save_masks
    M, B, C = (np.arange(12, dtype=np.int32).reshape(3, 4) + k for k in (0, 100, 200))
    with tempfile.TemporaryDirectory() as d:
        save_masks(Path(d), "IMG-0001", M, B)
        assert load_masks(Path(d), "IMG-0001", M.shape, ("fl",)) is None  # 없으면 None
        save_masks(Path(d), "IMG-0001", M, B, C)
        M2, B2 = load_masks(Path(d), "IMG-0001", M.shape)
        (C2,) = load_masks(Path(d), "IMG-0001", M.shape, ("fl",))
        assert (M2 == M).all() and (B2 == B).all() and (C2 == C).all()


def result(**kw):
    """process_pair 결과 중 QC가 보는 칸만 — 기본값은 정상 사진."""
    r = dict(corr=[0.3, 0.3], sat_pct=2.6,
             cells=[dict(src="cellpose", cls="bright")] * 80 + [dict(src="fl_supp", cls="bright")] * 10)
    r.update(kw)
    return r


def test_qc_quiet_on_normal_photo():
    assert qc(result(), CFG) == []


def test_qc_low_registration_corr():
    w = qc(result(corr=[0.0, 0.02]), CFG)
    assert any("정렬" in x for x in w), w


def test_qc_high_supplement_fraction():
    """셈 세포(칼세인 없는 것 제외) 중 보충이 절반 이상: 50 / (40 + 50) = 56 % → 경고."""
    cells = ([dict(src="cellpose", cls="bright")] * 40 + [dict(src="cellpose", cls="neg")] * 30
             + [dict(src="fl_supp", cls="bright")] * 50)
    w = qc(result(cells=cells), CFG)
    assert any("보충" in x for x in w), w


def test_qc_few_reference_cells():
    """칼세인 세기 기준을 정한 주 분할 세포(칼세인 있는 것)가 2개뿐 → 경고. 칼세인 없는 20개는 세지 않는다."""
    cells = ([dict(src="cellpose", cls="bright")] * 2 + [dict(src="cellpose", cls="neg")] * 20
             + [dict(src="fl_supp", cls="bright")])
    w = qc(result(cells=cells), CFG)
    assert any("기준" in x for x in w), w


def test_qc_saturation():
    w = qc(result(sat_pct=11.1), CFG)
    assert any("포화" in x for x in w), w


def test_wall_lines_drop_off_direction_lines():
    """가장자리 선: 그 사진 벽 주 방향(가로 · 세로)에서 4° 넘게 어긋난 선(늘어선 세포 · 긁힌 자국)은 뺀다.
    카메라가 9° 돌아간 사진의 벽은 남아야 한다."""
    import math
    from cellcount.combine import wall_lines

    def seg(x, y, deg, n=1000):
        r = math.radians(deg)
        return (x, y, round(x + n * math.cos(r)), round(y + n * math.sin(r)))

    walls = [seg(0, 100, 9), seg(0, 130, 9), seg(800, 0, 99), seg(830, 0, 99.5)]  # 9° 돌아간 가로벽 · 세로벽(벽마다 선 둘)
    row = seg(0, 500, 14.5, 800)  # 벽 방향에서 5.5° 어긋난 세포 줄
    assert wall_lines(walls + [row], 4) == walls
    assert wall_lines([], 4) == []


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for f in tests:
        f()
        print("OK ", f.__name__)
    print(f"단위 검사 {len(tests)}개 통과")
