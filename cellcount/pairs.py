"""런 폴더(또는 고른 사진)에서 FL(형광) · BF 사진을 가려 같은 자리 짝을 만든다.
- 종류: 색으로 판정 — FL은 녹색이 R · B보다 1.5배 넘게 밝고 R 평균 < 80. 어두운 사진(G < 40)에서 빨강이 2배 넘으면 PI,
  파랑이 2배 넘으면 HO(Hoechst). 나머지는 BF(위상차, 주황 또는 회색).
- 짝: 같은 폴더(칩 · 자리)에서 촬영 시각 순으로, FL 바로 앞의 BF가 max_gap_s 안이면 짝. 시각이 없으면 IMG 번호가 바로 앞(−1)인 BF.
- 핵 모드(PI · Hoechst): 런 폴더 짝표(csv)에 적힌 대로 BF · PI · Hoechst 세 장, 짝표에 없으면 연달아 찍은 BF → PI · Hoechst 세 장(_nuc_sets).
  결과는 dict(fl=Hoechst 행, pi=PI 행, bf=BF 행) — fl 자리에 Hoechst를 두어 run · --only · 앱이 칼세인과 같은 길로 돈다.
  같은 자리에서 칼세인까지 찍었으면(3색, 짝표의 'Calcein 파일' 칸 또는 연달아 찍은 네 장) ca=칼세인 행이 더 들고, 그 칼세인은 칼세인 짝으로 따로 세지 않는다.
"""
import csv
import os
import re
from datetime import datetime
from pathlib import Path

import cv2
from PIL import Image

from .config import nfc, resolve

TAG = re.compile(r"IMG-(\d+)")


def exif_info(path: Path):
    """촬영 시각 · 노출(s) · ISO(모르면 None)."""
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            sub = ex.get_ifd(0x8769)
            t = sub.get(0x9003) or ex.get(0x0132)
            expo, iso = sub.get(0x829A), sub.get(0x8827)
        ts = datetime.strptime(str(t), "%Y:%m:%d %H:%M:%S") if t else None
        iso = iso[0] if isinstance(iso, tuple) else iso
        return ts, (float(expo) if expo is not None else None), (int(iso) if iso else None)
    except Exception:
        return None, None, None


def kind_of(path: Path) -> str:
    im = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_8)
    if im is None:
        return "?"
    b, g, r = (float(im[..., i].mean()) for i in range(3))
    if g > 1.5 * max(r, b) and r < 80:
        return "FL"
    if g < 40 and r >= 3 and r > 2 * max(g, b):
        return "PI"
    if g < 40 and b >= 3 and b > 2 * max(g, r):
        return "HO"
    return "BF"


def pair_table(base: Path) -> dict:
    """런 폴더의 BF ↔ 형광 짝표(csv에 'BF 파일' · 'PI 파일' · 'Hoechst 파일' 칸, 3색 런이면 'Calcein 파일'도)가 있으면 {형광 파일 이름: BF 파일 이름}.
    BF를 먼저 다 찍어 번호로 짝을 알 수 없을 때 쓴다."""
    out = {}
    for f in sorted(Path(base).glob("*.csv")):
        try:
            with open(f, encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.DictReader(fh))
        except (OSError, UnicodeDecodeError, csv.Error):
            continue
        if not rows or not {"BF 파일", "PI 파일", "Hoechst 파일"} <= set(rows[0]):
            continue
        for r in rows:
            for k in ("PI 파일", "Hoechst 파일", "Calcein 파일"):
                if r["BF 파일"] and r.get(k):
                    out[nfc(r[k])] = nfc(r["BF 파일"])
    return out


def rows_for(paths, base: Path) -> list[dict]:
    """사진 파일들 → 행(종류 · 촬영 시각 · 노출). base = 상대 경로(rel)의 기준 폴더(런 폴더 또는 고른 사진의 공통 폴더)."""
    rows, b, table = [], nfc(base).rstrip(os.sep), pair_table(base)
    for p in sorted(Path(x) for x in paths):
        if p.suffix.lower() not in (".jpg", ".jpeg") or p.name.startswith(".") or not p.is_file():
            continue
        m = TAG.search(p.name)
        if not m:
            continue
        ts, expo, iso = exif_info(p)
        full = nfc(p)  # 맥 선택 창 경로는 한글이 분해형(NFD)일 수 있어 NFC로 비교
        rel = full[len(b) + 1:] if full.startswith(b + os.sep) else nfc(p.name)
        rows.append(dict(path=p, tag=f"IMG-{int(m.group(1)):04d}", num=int(m.group(1)), folder=p.parent,
                         rel=rel, time=ts, exposure=expo, iso=iso, kind=kind_of(p), bf_name=table.get(nfc(p.name))))
    return rows


def scan(run: Path) -> list[dict]:
    return rows_for(run.rglob("*"), run)


def selection_base(paths, exp: Path) -> Path:
    """고른 사진들의 기준 폴더: 실험 폴더의 한 런 안이면 그 런 폴더(결과가 output/<런>/에 모이게), 아니면 공통 상위 폴더."""
    common = nfc(os.path.commonpath([str(Path(p).parent) for p in paths]))
    e = nfc(exp).rstrip(os.sep)
    if common.startswith(e + os.sep):
        return resolve(Path(e) / common[len(e) + 1:].split(os.sep)[0])
    return resolve(common)


def _nuc_sets(rs: list[dict]) -> tuple[list[dict], set]:
    """한 폴더(촬영 순)의 핵 모드 짝(세 장, 칼세인까지 찍었으면 네 장) · 거기 든 형광 사진들의 id.
    짝표 이름(bf_name)이 있는 사진은 짝표대로 — 같은 BF 이름의 PI 하나 + Hoechst 하나(+ 칼세인 하나).
    짝표에 없는 것은 연달아 찍은 BF → 형광 넷 또는 셋(순서 무관)만. 시각 간격은 보지 않는다 — 큐브를 바꾸면 PI → Hoechst가
    2분 가까이 걸리기도 해서(11–117 s), 간격으로 끊으면 다음 자리 사진과 엇갈려 묶인다. 나머지는 짝 없음."""
    bf = {nfc(r["path"].name): r for r in rs if r["kind"] == "BF"}
    pairs, used, groups = [], set(), {}

    def add(b, g):  # g = 형광 사진들. PI · Hoechst가 하나씩이면 짝(칼세인은 하나일 때만 같이)
        one = {k: v[0] for k in ("HO", "PI", "FL") if len(v := [r for r in g if r["kind"] == k]) == 1}
        if {"HO", "PI"} <= set(one):
            pairs.append(dict(fl=one["HO"], pi=one["PI"], bf=b, **({"ca": one["FL"]} if "FL" in one else {})))
            used.update(id(r) for r in one.values())

    for r in rs:
        if r["kind"] != "BF" and r.get("bf_name") in bf:
            groups.setdefault(r["bf_name"], []).append(r)
    for name, g in groups.items():
        add(bf[name], g)
    for i, b in enumerate(rs):
        for n in (3, 2):  # BF 바로 뒤 형광 셋(칼세인까지), 아니면 둘
            g = rs[i + 1:i + 1 + n]
            if b["kind"] == "BF" and sorted(r["kind"] for r in g) == sorted(("HO", "PI", "FL")[:n]) and not any(r.get("bf_name") for r in g):
                add(b, g)
                break
    return pairs, used


def make_pairs(rows: list[dict], max_gap_s: float = 30) -> tuple[list[dict], list[dict]]:
    pairs, unpaired = [], []
    by_folder: dict = {}
    for r in rows:
        by_folder.setdefault(r["folder"], []).append(r)
    for _, rs in by_folder.items():
        rs.sort(key=lambda r: (r["time"] or datetime.min, r["num"]))
        p, used = _nuc_sets(rs)  # 핵 모드(PI · Hoechst(· 칼세인) · BF)
        pairs += p
        unpaired += [r for r in rs if r["kind"] in ("PI", "HO") and id(r) not in used]
        last_bf = None
        for r in rs:
            if r["kind"] == "BF":
                last_bf = r
                continue
            if r["kind"] != "FL" or id(r) in used:
                continue
            ok = False
            if last_bf is not None:
                if r["time"] and last_bf["time"]:
                    gap = (r["time"] - last_bf["time"]).total_seconds()
                    ok = 0 <= gap <= max_gap_s
                else:
                    ok = r["num"] - last_bf["num"] == 1
            if ok:
                pairs.append(dict(fl=r, bf=last_bf))
                last_bf = None
            else:
                unpaired.append(r)
    pairs.sort(key=lambda p: p["fl"]["num"])
    return pairs, unpaired


def label_of(row: dict) -> str:
    """폴더 경로에서 팔 · 칩 이름을 만든다(예: 조건A/칩3 → 조건A 칩3)."""
    parts = [nfc(x) for x in Path(row["rel"]).parts[:-1]]
    return " ".join(parts) if parts else "-"
