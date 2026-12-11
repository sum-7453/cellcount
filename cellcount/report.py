"""결과 내보내기: 테두리 그림(FL · BF 같은 테두리) · 세포 목록 csv · 요약 csv · 검토 페이지(html)."""
import csv
import json
from html import escape
from pathlib import Path

import cv2
import numpy as np
from skimage.segmentation import find_boundaries

from . import METHOD, __version__

COL = {"bright": (255, 0, 255), "weak": (0, 230, 255), "neg": (255, 200, 0), "edge": (0, 140, 255)}
CLS_KO = {"bright": "칼세인 밝음", "weak": "칼세인 약함", "neg": "BF에만"}
SRC_KO = {"cellpose": "Cellpose(BF+FL)", "fl_supp": "FL 보충", "bf_only": "BF 단독 Cellpose"}


def render(fl, b_full, lab, cells, band, out_scale=0.4, ids=True):
    """FL · BF 위에 같은 테두리와 번호. lab · band는 작업 배율 지도."""
    H, W = fl.shape[:2]
    oh, ow = int(round(H * out_scale)), int(round(W * out_scale))
    L = cv2.resize(lab.astype(np.float32), (ow, oh), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    flv = cv2.resize(fl, (ow, oh), interpolation=cv2.INTER_AREA)
    bv = cv2.resize(b_full, (ow, oh), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(bv, [1, 99])
    bfv = cv2.cvtColor(np.clip((bv - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    bd = cv2.dilate(find_boundaries(L, mode="inner").astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    cmap = np.zeros((L.max() + 1, 3), np.uint8)
    for c in cells:
        cmap[c["id"]] = COL["edge"] if c["edge"] else COL[c["cls"]]
    Bd = cv2.resize(band.astype(np.uint8), (ow, oh), interpolation=cv2.INTER_NEAREST)
    bdb = find_boundaries(Bd > 0, mode="inner")
    outs = []
    for base in (flv.copy(), bfv.copy()):
        base[bd] = cmap[L[bd]]
        base[bdb] = (0, 100, 200)
        if ids:
            for c in cells:
                x, y = int(c["cx_full"] * out_scale), int(c["cy_full"] * out_scale)
                cv2.putText(base, str(c["id"]), (x - 6, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(base, str(c["id"]), (x - 6, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        outs.append(base)
    return outs


def crop_full(fl, b_full, lab, cells, MS, box, band=None):
    """원본 해상도로 자른 FL | BF 나란히(같은 테두리 · 번호). box = (x0, y0, x1, y1) 원본 px, lab · band는 작업 배율 MS 지도."""
    x0, y0, x1, y1 = box
    H, W = lab.shape
    yy = np.clip((np.arange(y0, y1) * MS).astype(int), 0, H - 1)
    xx = np.clip((np.arange(x0, x1) * MS).astype(int), 0, W - 1)
    L = lab[np.ix_(yy, xx)]
    bd = cv2.dilate(find_boundaries(L, mode="inner").astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    cmap = np.zeros((int(lab.max()) + 1, 3), np.uint8)
    for c in cells:
        cmap[c["id"]] = COL["edge"] if c["edge"] else COL[c["cls"]]
    b = b_full[y0:y1, x0:x1]
    lo, hi = np.percentile(b, [1, 99])
    bv = cv2.cvtColor(np.clip((b - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    outs = []
    for base in (fl[y0:y1, x0:x1].copy(), bv):
        base[bd] = cmap[L[bd]]
        if band is not None:
            Bd = band[np.ix_(yy, xx)]
            base[find_boundaries(Bd, mode="inner")] = (0, 100, 200)
        for c in cells:
            x, y = int(c["cx_full"] - x0), int(c["cy_full"] - y0)
            if 0 <= x < base.shape[1] and 0 <= y < base.shape[0]:
                cv2.putText(base, str(c["id"]), (x - 10, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(base, str(c["id"]), (x - 10, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        outs.append(base)
    return outs


def edge_note(segs):
    import math
    v = h = False
    for x1, y1, x2, y2 in segs:
        a = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180
        if abs(a - 90) <= 12:
            v = True
        else:
            h = True
    if not (v or h):
        return "BF에서 홈 가장자리 선을 찾지 못함"
    return "BF에서 찾은 홈 가장자리: " + " · ".join(k for k, f in (("세로 선", v), ("가로 선", h)) if f) + " (주황 테두리 띠)"


def write_cells_csv(path: Path, results: list[dict]):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["사진(FL)", "같은자리BF", "자리", "BF이동_x_px", "BF이동_y_px", "세포번호", "중심x_원본px", "중심y_원본px",
                    "넓이_원본px2", "칼세인_상대세기", "분류", "홈가장자리띠", "출처"])
        for r in results:
            for c in r["cells"]:
                w.writerow([r["tag"], r["bf_tag"], r["label"], r["shift"][0], r["shift"][1], c["id"], c["cx_full"], c["cy_full"],
                            c["area_full_px"], c["peak_rel"], CLS_KO[c["cls"]], "예" if c["edge"] else "", SRC_KO[c["src"]]])


def write_summary_csv(path: Path, results: list[dict]):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["사진(FL)", "같은자리BF", "자리", "FL노출_s", "포화_%", "칼세인밝음_셈", "칼세인약함", "BF에만", "홈가장자리띠",
                    "QC경고", "방법"])
        for r in results:
            k = r["counts"]
            w.writerow([r["tag"], r["bf_tag"], r["label"], r["exposure"], r["sat_pct"], k["bright"], k["weak"], k["neg"], k["edge"],
                        " · ".join(r.get("qc", [])), f"cellcount {__version__} · {METHOD}"])


def viewer_html(title: str, results: list[dict], cfg: dict, app=None, version=None, method=None) -> str:
    """검토 화면 HTML. app = {path, back}이면 앱 안 화면(메모는 결과 폴더의 검토메모.json),
    없으면 보기 전용 review.html. version · method = 그 결과를 만든 판(앱이 예전 결과를 그릴 때)."""
    tpl = (Path(__file__).parent / "viewer_template.html").read_text(encoding="utf-8")
    if any(r.get("mode") == "nuclei" for r in results):  # Hoechst · PI 핵 모드(임시) — 같은 틀, 칸 · 합계 · 범례만 다름
        from .nuclei import view_data
        js = json.dumps(view_data(title, results, cfg, app, version, method), ensure_ascii=False).replace("<", "\\u003c")
        return tpl.replace("__TITLE__", escape(title)).replace("__DATA__", js)
    images = []
    for r in results:
        notes = [*(f"⚠ {q}" for q in r.get("qc", [])), f"같은 자리 BF: {r['bf_tag']} (FL 좌표로 {r['shift'][0]:+.0f}, {r['shift'][1]:+.0f} px 옮김, 상관 {r['corr'][0]} → {r['corr'][1]})",
                 edge_note(r["segs"]), f"원본: {r.get('fl_file', r['tag'])} · 분할 {r.get('masks', '')}"]
        notes = [escape(n) for n in notes]  # 화면이 HTML로 끼워 넣으므로 파일 이름 등의 < & 를 글자로
        images.append(dict(id=r["tag"], chip=escape(r["label"]), exposure=f"{r['exposure']} s" if r["exposure"] else "-", sat=r["sat_pct"],
                           counts=r["counts"], qc=r.get("qc", []), shift=f"{r['shift'][0]:+.0f}, {r['shift'][1]:+.0f}", w=r["w"], h=r["h"],
                           full_w=r["full_shape"][1],
                           fl=f"img/{r['tag']}_FL.jpg", bf=f"img/{r['tag']}_BF.jpg", notes=notes, main=r["counts"]["bright"]))
    s = cfg["segment"]
    c = cfg["classify"]
    kinds = [["bright", "칼세인 밝음", "bright"], ["weak", "약함", "weak"], ["neg", "BF에만", "neg"], ["edge", "가장자리 띠", "edge"]]
    data = dict(images=images, title=title, app=app, kinds=kinds,
                totals=[[sum(r["counts"][k] for r in results), t + ("(셈)" if k == "bright" else "")] for k, t, _ in kinds],
                subtitle=(f"{title}: 같은 자리 BF와 형광을 함께 넣어 세포를 하나씩 나누고(Cellpose-SAM), 칼세인 세기로 살아 붙은 세포인지 판정했습니다. "
                          + ("테두리를 확대해 보며 잘 나뉘었는지 확인하고, 틀린 번호 · 놓친 곳은 사진마다 메모에 적거나 [보정]으로 세포 수를 고치세요"
                             "(요약.csv '보정셈')."
                             if app else "테두리를 확대해 보며 잘 나뉘었는지 확인하세요(보기 전용).")),
                method=(f"cellcount {version or __version__} · {method or METHOD}. 분할 배율 {s['scale']}, cellprob {s['cellprob']}, flow {s['flow']}. "
                        f"'약함' = 그 사진 칼세인 세포 세기 중앙값의 {int(c['weak_frac_of_median'] * 100)} % 미만, "
                        f"'BF에만' = 기준의 {int(c['neg_frac_of_ref'] * 100)} % 미만. 홈 가장자리 띠 ±{c['edge_band_full_px']} px(원본). "
                        f"원본 기준 지름 {c['min_diameter_full_px']} px보다 작은 조각은 버림. 사진 전체를 셈(분석 영역 미적용)."))
    js = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")  # 문자열에 </script> · <!-- 가 있어도 스크립트가 끊기지 않게
    return tpl.replace("__TITLE__", escape(title)).replace("__DATA__", js)


def write_viewer(out: Path, title: str, results: list[dict], cfg: dict):
    (out / "review.html").write_text(viewer_html(title, results, cfg), encoding="utf-8")


def fluor(c: dict) -> str:
    """세포의 형광 세기 한 토막: 칼세인 상대 세기, 핵 모드 세포면 Hoechst · PI z(3색이면 칼세인 DN까지)."""
    if "peak_rel" in c:
        return f"칼세인 {c['peak_rel']}"
    s = f"핵 없음(Hoechst 봉우리 {c['ho_dn']} DN)" if c["cls"] == "caonly" else f"Hoechst z {c['ho']} · PI z {c['pi']}"
    return s + (f" · 칼세인 {c['ca_dn']} DN{'(PI+인데 칼세인+ = 겹침)' if c['both'] else ''}" if c.get("ca_dn") is not None else "")


def cell_line(c: dict) -> str:
    return (f"{c['cls']} · 출처 {c['src']} · {fluor(c)} · 넓이 {c['area_full_px']} px² · "
            f"중심 ({c['cx_full']:.0f}, {c['cy_full']:.0f}){' · 가장자리 띠' if c.get('edge') else ''}")


def near_cells(info: dict, x: float, y: float, r: float, k: int = 3) -> list:
    """원본 좌표 (x, y)에서 가까운 세포 k개 중 r px 안인 것 → [(세포, 거리)]."""
    d = sorted(((c, ((c["cx_full"] - x) ** 2 + (c["cy_full"] - y) ** 2) ** 0.5) for c in info["cells"]), key=lambda t: t[1])
    return [(c, dist) for c, dist in d[:k] if dist < r]


def crop_panel(out: Path, info: dict, pts, pad: float = 120, marks: bool = False):
    """세포 · 좌표 주변을 원본 해상도로 잘라 FL | BF 나란히(같은 테두리 · 번호, marks면 좌표에 빨간 +).
    원본을 못 찾으면 검토 그림(테두리 포함, 0.4배)에서 자른다. 반환: (그림, (x0, x1, y0, y1) 원본 px)."""
    from .config import resolve
    from .imaging import read, shift_bf

    tag = info["tag"]
    H, W = info["full_shape"]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1 = int(max(0, min(xs) - pad)), int(min(W, max(xs) + pad))
    y0, y1 = int(max(0, min(ys) - pad)), int(min(H, max(ys) + pad))
    tiles = None
    meta_p, lab_p = out / "설정.json", out / "labels" / f"{tag}.png"
    if meta_p.exists() and lab_p.exists():
        run = resolve(json.loads(meta_p.read_text(encoding="utf-8"))["run"])
        fp, bp = run / info["fl_file"], run / info["bf_file"]
        if fp.exists() and bp.exists():
            lab = cv2.imread(str(lab_p), cv2.IMREAD_UNCHANGED).astype(np.int32)
            tiles = crop_full(read(fp), shift_bf(read(bp), info["shift"]), lab, info["cells"], info["scale"], (x0, y0, x1, y1))
            mark = [(int(p[0] - x0), int(p[1] - y0)) for p in pts] if marks else []
    if tiles is None:  # 원본이 없으면 검토 그림(테두리 포함, 0.4배)에서
        sc = info["w"] / W
        fl = cv2.imread(str(out / "img" / f"{tag}_FL.jpg"))
        bf = cv2.imread(str(out / "img" / f"{tag}_BF.jpg"))
        tiles = [im[int(y0 * sc):int(y1 * sc), int(x0 * sc):int(x1 * sc)] for im in (fl, bf)]
        mark = [(int((p[0] - x0) * sc), int((p[1] - y0) * sc)) for p in pts] if marks else []
    k = min(4.0, max(1.0, 420 / max(1, tiles[0].shape[0])), 900 / max(1, tiles[0].shape[1]))
    tiles = [cv2.resize(t, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA) for t in tiles]
    for t in tiles:
        for mx, my in mark:
            cv2.drawMarker(t, (int(mx * k), int(my * k)), (0, 0, 255), cv2.MARKER_CROSS, 28, 2)
    sep = np.full((tiles[0].shape[0], 6, 3), 255, np.uint8)
    return np.hstack([tiles[0], sep, tiles[1]]), (x0, x1, y0, y1)
