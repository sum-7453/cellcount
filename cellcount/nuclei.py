"""Hoechst · PI 핵 모드(임시 0.1, 검증 전).
BF(위상차)로 세포 테두리를, Hoechst(파랑 · 모든 핵) · PI(빨강 · 죽은 핵)로 산/죽은 세포를 정한다.
1. 채널마다 배경 뺀 신호 지도(밝기 단위 DN) — 원본의 1/2 크기(핵 지름 약 40 px → 20 px)
2. PI → Hoechst: 필터 큐브만 바꿔도 몇 px 어긋남 → 핵 지도끼리 상관으로 소수점 이동을 재서 PI를 옮김(봉우리가 약하면 기본값)
3. 핵 = 핵 크기 띠 지도에서 Hoechst나 PI가 잡음의 fg_z배 넘고 min_dn보다 밝은 곳. 붙은 핵은 거리 지도 봉우리로 나누고,
   덩이마다 자기 봉우리의 절반 이상만 남기고(PI는 죽은 세포 세포질까지 물들어 번진다), 작거나 긴 것(섬유 · 벽선)은 버림.
   핵 안 PI가 잡음의 pi_z배 넘고 min_dn보다 밝으면 → 죽음, 아니면 삶
4. BF → 핵: BF를 따로 찍으면 수백 px 어긋남 → BF 질감(세포 있는 곳) ↔ 핵 지도 상관(1/4 크기, 화면 전체 범위)으로 BF를 옮김
5. BF 세포(Cellpose, BF만)마다 안의 핵: 1개 → 그 판정 · 2개 이상 → 핵마다 세포 · 0개 → '핵 안 보임'(따로, 생존율 밖).
   BF 세포 밖 핵 → 'BF가 놓친 세포'(BF 사진 밖이면 'BF 밖') — 그래서 산 · 죽은 세포 수 = 핵 수
6. 구덩이 네모(2026-11-26): BF의 밝고 가는 벽 선으로 네모를 찾아 핵 좌표로 옮기고, 벽 선에서 칼세인 홈 가장자리 띠만큼 안쪽만 센다.
   중심이 그 밖(벽 띠 포함)인 세포 · 핵은 '네모 밖'(셈 밖). 네모를 못 찾으면 사진 전체를 세고 QC 경고
7. 3색(2026-12-01): 같은 자리 칼세인 사진(짝의 ca)까지 있으면 핵마다 칼세인을 재서 산을 둘로 나눈다(add_calcein, 11-24 합의 기준).
   PI+ → 죽음(칼세인도 밝으면 '겹침' 표시) · PI 없고 칼세인+ → 산 · PI 없고 칼세인 없음 → 애매(셈 밖) · 핵 없는 칼세인 물체 → 칼세인만(산 후보, 셈 밖).
   칼세인은 Hoechst에 맞추고, 맞춰졌으면 BF 정렬에도 쓴다. 칼세인 사진이 없는 짝(Hoechst · PI · BF)은 1–6 그대로 — 새 칸 · 새 그림이 생기지 않는다
값은 config.toml [nuclei].
"""
import csv
import itertools
from html import escape
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from skimage.measure import regionprops
from skimage.morphology import local_maxima, reconstruction
from skimage.segmentation import find_boundaries, watershed

from . import __version__

NUC_METHOD = ("핵 모드 임시 0.1(2026-11-25, 검증 전): BF만 Cellpose 세포 + Hoechst ∪ PI 핵(핵 크기 띠 · 봉우리 절반 · 거리 지도로 나눔), "
              "핵 안 PI로 산/죽음 · BF 세포 밖 핵은 따로 더함 · 구덩이 네모(BF 벽 선) 안만 셈(11-26)")
NUC_METHOD3 = NUC_METHOD + (" · 3색(12-01, 검증 전): 칼세인도 찍은 자리는 PI 없는 핵을 핵 안 칼세인으로 산 / 애매로 나누고, "
                            "핵 없는 칼세인 물체는 '칼세인만'으로 따로")
H = 2  # 신호 지도 = 원본의 1/H 크기
# BGR: 초록 · 노랑 · 하늘 · 회색(네모 밖, 셈 밖) · 주황(세는 네모 선 — 칼세인 가장자리 띠와 같은 색) · 3색: 흰 애매 · 자홍 겹침 · 연보라 칼세인만
COL = {"live": (80, 220, 80), "dead": (0, 230, 255), "nonuc": (255, 200, 0), "outside": (150, 150, 150), "pit": (0, 140, 255),
       "amb": (255, 255, 255), "both": (255, 0, 255), "caonly": (255, 150, 180)}
CLS_KO = {"live": "산(Hoechst만)", "dead": "죽음(PI+)", "nonuc": "핵 안 보임(BF만)", "amb": "애매(PI · 칼세인 없음)", "caonly": "칼세인만(핵 없음)"}
SRC_KO = {"bf": "BF 세포", "nuc": "BF가 놓친 핵", "out": "BF 사진 밖 핵", "ca": "칼세인 물체"}


def _half(a):
    return cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA)


def signal_map(ch) -> np.ndarray:
    """한 채널(원본 크기) → 반 크기 신호 지도 = 값 − 넓은 배경(밝기 단위 DN, σ1.5로 흐림).
    배경 = 1/4 크기에서 원본 164 px 원으로 깎은 바닥(opening, 핵보다 훨씬 큼).
    깎기 전에 흐린다 — 안 그러면 잡음 최솟값 때문에 바닥이 낮게 잡히고, 사진 가장자리(원 안 화소가 적은 곳)에서 더 낮아 가짜 핵이 생긴다.
    잡음으로 나누지 않는다: 어두운 JPEG 채널은 잡음이 0.2 DN도 안 되게 재져서 1 DN짜리 얼룩도 '잡음의 5배'가 된다(아주 어두운 PI 사진)."""
    a = _half(np.asarray(ch, np.float32))
    q = cv2.GaussianBlur(_half(a), (0, 0), 3)
    bg = cv2.GaussianBlur(cv2.morphologyEx(q, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))), (0, 0), 5)
    d = cv2.GaussianBlur(a - cv2.resize(bg, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR), (0, 0), 1.5)
    return d - float(np.median(d[::4, ::4]))


def _bp(a):
    """핵 크기 띠만(넓은 얼룩 빼고 양수만) — 상관용."""
    return np.clip(a - cv2.GaussianBlur(a, (0, 0), 12), 0, None)


def _reg(A, B, R):
    """A(x + d) ≈ B(x)인 작은 이동 d(이 크기 px, |d| ≤ R, 포물선으로 소수점) · 봉우리 상관(범위 끝이면 0)."""
    A = (A - A.mean()) / (A.std() + 1e-9)
    B = (B - B.mean()) / (B.std() + 1e-9)
    C = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(A) * np.conj(np.fft.rfft2(B)), s=A.shape)) / A.size
    cy, cx = A.shape[0] // 2, A.shape[1] // 2
    W = C[cy - R:cy + R + 1, cx - R:cx + R + 1]
    iy, ix = np.unravel_index(np.argmax(W), W.shape)
    if not (0 < iy < 2 * R and 0 < ix < 2 * R):
        return (float(ix - R), float(iy - R)), 0.0

    def sub(m, c, p):
        den = m - 2 * c + p
        return 0.0 if abs(den) < 1e-12 else 0.5 * (m - p) / den

    return (ix - R + sub(*W[iy, ix - 1:ix + 2]), iy - R + sub(*W[iy - 1:iy + 2, ix])), float(W[iy, ix])


def pi_shift(pi, ho, cfg):
    """PI를 Hoechst에 맞출 이동(원본 px, 소수점 — warpAffine [[1, 0, x], [0, 1, y]]로 PI에 준다) · 상관 봉우리.
    둘 다 반 크기 신호 지도, ±pi_search_px 안. 봉우리가 pi_min_corr보다 낮으면 잰 값을 믿지 않는다."""
    (dx, dy), pk = _reg(_bp(pi), _bp(ho), int(cfg["nuclei"]["pi_search_px"] / H))
    return (-dx * H, -dy * H), pk


def _move(a, shift, flags=cv2.INTER_LINEAR):
    """반 크기 지도를 shift(원본 px)만큼 옮긴다."""
    return cv2.warpAffine(a, np.float32([[1, 0, shift[0] / H], [0, 1, shift[1] / H]]), (a.shape[1], a.shape[0]), flags=flags)


def bf_shift(bf, nucmap, cfg):
    """BF(원본 크기 회색)를 핵 지도(반 크기 신호 지도)에 맞출 큰 이동(원본 px) · 봉우리 비(가장 큰 ÷ 60 px 밖 다음 봉우리).
    1/4 크기에서 BF 질감(국소 대비 = 세포가 있는 곳)과 핵 지도를 화면 전체 범위로 상관(둘이 40 % 넘게 겹치는 이동만)."""
    S = 2 * H
    g = cv2.resize(np.asarray(bf, np.float32), None, fx=1 / S, fy=1 / S, interpolation=cv2.INTER_AREA)
    hp = g - cv2.GaussianBlur(g, (0, 0), 8)
    A = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 4))
    B = cv2.GaussianBlur(cv2.resize(np.clip(nucmap, 0, None), (A.shape[1], A.shape[0]), interpolation=cv2.INTER_AREA), (0, 0), 3)
    A = (A - A.mean()) / (A.std() + 1e-9)
    B = (B - B.mean()) / (B.std() + 1e-9)
    h, w = A.shape
    P, Q = np.zeros((2 * h, 2 * w), np.float32), np.zeros((2 * h, 2 * w), np.float32)
    P[:h, :w], Q[:h, :w] = A, B
    C = np.fft.irfft2(np.fft.rfft2(P) * np.conj(np.fft.rfft2(Q)), s=P.shape)
    O = np.outer(h - np.abs(np.fft.fftfreq(2 * h, 1 / (2 * h))), w - np.abs(np.fft.fftfreq(2 * w, 1 / (2 * w))))  # 이동마다 겹친 넓이
    M = np.where(O > 0.4 * h * w, C / np.maximum(O, 1), -9.0)
    iy, ix = np.unravel_index(np.argmax(M), M.shape)
    best = float(M[iy, ix])
    M = np.roll(M, (h - iy, w - ix), axis=(0, 1))  # 봉우리를 가운데로(작은 이동도 둘레를 바르게 지우게)
    M[h - 15:h + 16, w - 15:w + 16] = -9.0
    dy, dx = (iy if iy < h else iy - 2 * h), (ix if ix < w else ix - 2 * w)
    return (-dx * S, -dy * S), best / max(float(M.max()), 1e-6)


def _ridge(g):
    """밝고 가는 선 지도(구덩이 벽): 조금 흐린 것 − 많이 흐린 것을 그 잡음(MAD)으로 나눈 양수."""
    d = cv2.GaussianBlur(g, (0, 0), 1.2) - cv2.GaussianBlur(g, (0, 0), 5)
    return np.clip(d / (1.4826 * float(np.median(np.abs(d - np.median(d)))) + 1e-6), 0, None)


def _wall(R, pos, a, b, w=6):
    """세로 벽 하나(가로 벽은 R.T로): 줄 a..b마다 pos ± w에서 가장 밝은 자리 → 밝기 가중 직선 x = p0·y + p1
    (직선 ±1.5 px 밖이거나 잡음의 2배보다 어두운 줄은 빼고 두 번 다시 맞춤).
    반환: (직선, 또렷함 = 직선 ±1.5 px에 밝게 든 줄 비율 — 벽이면 1에 가깝다)."""
    t = np.arange(a, b)
    lo = max(pos - w, 0)
    band = R[a:b, lo:pos + w + 1]
    x, v = lo + band.argmax(1), band.max(1) + 1e-6
    p = np.polyfit(t, x, 1, w=v)
    for _ in range(2):
        ok = (np.abs(np.polyval(p, t) - x) <= 1.5) & (v >= 2)
        if ok.sum() < 5:
            return p, 0.0
        p = np.polyfit(t[ok], x[ok], 1, w=v[ok])
    return p, float(ok.mean())


def find_pit(bf, cfg):
    """BF(원본 크기 회색)의 구덩이 네모 → dict(corners = 벽 선 꼭짓점 [좌상, 우상, 우하, 좌하] 원본 px,
    fit = 변마다 또렷함 [왼, 오른, 위, 아래]). 네 변 중 둘 이상이 pit_min_fit 미만이면 None(네모가 사진에 다 안 들어옴 · 벽이 안 보임).
    1/8 크기 선 지도를 −3…3°(0.5°씩) 돌려 가며, 세로 · 가로로 더한 막대의 큰 봉우리(벽 후보) 8개씩으로 만든 네모 중
    한 변이 사진 짧은 변의 30 % 이상 · 가로 · 세로가 6 % 안으로 같고 네 변(모서리 쪽 12 % 빼고)이 가장 밝은 것
    → 변마다 따로 직선을 맞춰(벽마다 조금씩 기울어도) 꼭짓점. 흐린 변 하나는 처음 찾은 자리(돌린 축에 나란한 선)를 쓴다."""
    S = 8
    R0 = _ridge(cv2.resize(np.asarray(bf, np.float32), None, fx=1 / S, fy=1 / S, interpolation=cv2.INTER_AREA))
    Hs, Ws = R0.shape
    best = None
    for ang in np.arange(-3, 3.01, 0.5):
        M = cv2.getRotationMatrix2D((Ws / 2, Hs / 2), float(ang), 1.0)
        R = cv2.warpAffine(R0, M, (Ws, Hs))
        cand = []
        for prof in (R.sum(0), R.sum(1)):  # 세로 벽 후보(x) · 가로 벽 후보(y)
            pk = find_peaks(prof, distance=6)[0]
            cand.append(pk[np.argsort(prof[pk])[::-1][:8]])
        for x1, x2, y1, y2 in itertools.product(cand[0], cand[0], cand[1], cand[1]):
            w, h = x2 - x1, y2 - y1
            if min(x1, y1) < 2 or x2 > Ws - 3 or y2 > Hs - 3 or w < 0.3 * min(Hs, Ws) or h <= 0 or abs(w - h) > 0.06 * max(w, h):
                continue
            mx, my = int(0.12 * w), int(0.12 * h)
            sc = (R[y1 + my:y2 - my, x1 - 1:x1 + 2].max(1).mean() + R[y1 + my:y2 - my, x2 - 1:x2 + 2].max(1).mean()
                  + R[y1 - 1:y1 + 2, x1 + mx:x2 - mx].max(0).mean() + R[y2 - 1:y2 + 2, x1 + mx:x2 - mx].max(0).mean())
            if best is None or sc > best[0]:
                best = (sc, M, R, (x1, x2, y1, y2))
    if best is None:
        return None
    _, M, R, (x1, x2, y1, y2) = best
    mx, my = int(0.12 * (x2 - x1)), int(0.12 * (y2 - y1))
    walls = [_wall(RR, pos, a, b) for RR, pos, a, b in ((R, x1, y1 + my, y2 - my), (R, x2, y1 + my, y2 - my),
                                                        (R.T, y1, x1 + mx, x2 - mx), (R.T, y2, x1 + mx, x2 - mx))]
    # 세로 벽 x = a·y + b · 가로 벽 y = c·x + d. 네모가 돌면 네 벽 기울기(−a, −a, c, c)가 같다 → 중앙값보다 2° 넘게 어긋난 벽은 0
    tilt = np.degrees(np.arctan([-walls[0][0][0], -walls[1][0][0], walls[2][0][0], walls[3][0][0]]))
    fit = [round(f, 2) if abs(t - np.median(tilt)) <= 2 else 0.0 for (_, f), t in zip(walls, tilt)]
    lines = [p if f >= cfg["nuclei"]["pit_min_fit"] else (0.0, float(pos)) for (p, _), f, pos in zip(walls, fit, (x1, x2, y1, y2))]
    if sum(f < cfg["nuclei"]["pit_min_fit"] for f in fit) >= 2:
        return None

    def corner(v, h):  # 세로 벽과 가로 벽이 만나는 점
        (a, b), (c, d) = v, h
        y = (c * b + d) / (1 - a * c)
        return [a * y + b, y]

    pl, pr, pt, pb = lines
    q = np.float32([corner(pl, pt), corner(pr, pt), corner(pr, pb), corner(pl, pb)])
    Mi = cv2.invertAffineTransform(M)
    return dict(corners=((q @ Mi[:, :2].T + Mi[:, 2] + 0.5) * S).round(1).tolist(), fit=fit)  # 1/8 화소 가운데 → 원본 px


def _band(a):
    """핵 크기 띠 통과(σ 2 − σ 10, 반 크기 px) → (밝기 DN, 그 띠 잡음(MAD)의 몇 배 z).
    세포 크기 번짐(PI는 죽은 세포 세포질까지 물든다)과 밝기 얼룩을 빼고, JPEG 덩어리 잡음까지 잡음으로 잰다."""
    d = cv2.GaussianBlur(a, (0, 0), 2) - cv2.GaussianBlur(a, (0, 0), 10)
    s = d[::4, ::4]
    med = float(np.median(s))
    d = d - med
    return d, d / max(1.4826 * float(np.median(np.abs(s - med))), 1e-6)


def find_nuclei(ho, pi, cfg):
    """핵 찾기 — ho · pi = 반 크기 신호 지도(PI는 Hoechst에 맞춘 것).
    1) 채널마다 핵 크기 띠 지도(_band). 그 채널이 핵을 '받친다' = z > fg_z 이고 밝기 > min_dn.
       받친 곳 → 거리 지도 봉우리로 덩이를 나눔(붙은 핵)
    2) 덩이마다 자기 봉우리(z)의 core_frac 이상인 곳만 핵(번짐 · 세포질 빼기) — 그 안에서 떨어진 조각은 따로 핵
    3) 작거나(지름 < min_diameter_px) 긴(긴 축 ÷ 짧은 축 > max_elongation) 조각은 버림(섬유 · 벽선)
    4) 핵 안 PI 평균이 z ≥ pi_z 이고 밝기 ≥ min_dn → 죽음, 아니면 삶
    반환: 핵 목록(n = 번호 지도의 번호, 중심 · 넓이는 원본 px, ho · pi = 핵 안 평균 z, ho_dn · pi_dn = 평균 밝기, cls = live | dead),
    번호 지도(반 크기)."""
    n = cfg["nuclei"]
    (dh, zh), (dp, zp) = _band(ho), _band(pi)
    m = np.maximum(np.where(dh > n["min_dn"], zh, 0), np.where(dp > n["min_dn"], zp, 0))
    fg = cv2.morphologyEx((m > n["fg_z"]).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    dt = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    # 봉우리 = 거리 지도를 h만큼 깎아 다시 쌓은 지도의 꼭대기 평지 — 사이 골이 h보다 얕은 봉우리들(납작한 섬유 등성이 포함)은 하나
    rec = reconstruction(dt - n["split_h_px"] / H, dt, method="dilation")
    lab = watershed(-dt, ndi.label(local_maxima(rec), structure=np.ones((3, 3)))[0], mask=fg > 0)
    amin = np.pi * (n["min_diameter_px"] / 2 / H) ** 2
    nuc, out = [], np.zeros(lab.shape, np.int32)
    for rp in regionprops(lab, intensity_image=m):
        y0, x0 = rp.slice[0].start, rp.slice[1].start
        core = rp.image & (m[rp.slice] >= n["core_frac"] * rp.intensity_max)
        for cp in regionprops(ndi.label(core, structure=np.ones((3, 3)))[0]):
            if cp.area < amin or cp.axis_major_length > n["max_elongation"] * max(cp.axis_minor_length, 1.0):
                continue
            ys, xs = cp.coords[:, 0] + y0, cp.coords[:, 1] + x0
            mho, mpi, bho, bpi = (float(v[ys, xs].mean()) for v in (zh, zp, dh, dp))
            dead = mpi >= n["pi_z"] and bpi >= n["min_dn"]
            nuc.append(dict(n=len(nuc) + 1, cx=round(float(xs.mean()) * H + 0.5, 1), cy=round(float(ys.mean()) * H + 0.5, 1),
                            area=int(cp.area * H * H), ho=round(mho, 1), pi=round(mpi, 1), ho_dn=round(bho, 1), pi_dn=round(bpi, 1),
                            cls="dead" if dead else "live"))
            out[ys, xs] = len(nuc)
    return nuc, out


def ca_labels(img, shape, shift):
    """칼세인 원본(BGR) → 칼세인 물체 번호 지도(반 크기 shape, shift 원본 px만큼 옮긴 Hoechst 좌표). 나누기는 칼세인 보충에 쓰는 flseg 그대로.
    flseg는 가로 1368 px로 줄이므로 세로 사진은 눕혀서 나눈다 — 그대로 넣으면 맞춰 둔 배율(0.25)이 아니라 0.375가 된다."""
    from .flseg import fl_labels
    tall = img.shape[0] > img.shape[1]
    lab = fl_labels(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE) if tall else img).astype(np.float32)
    lab = cv2.rotate(lab, cv2.ROTATE_90_COUNTERCLOCKWISE) if tall else lab
    return _move(cv2.resize(lab, shape[::-1], interpolation=cv2.INTER_NEAREST), shift, cv2.INTER_NEAREST).astype(np.int32)


def add_calcein(nuc, nl, cal, lab, ho, cfg):
    """3색 판정 — 핵마다(번호 지도 nl) 칼세인 신호 지도(cal, Hoechst에 맞춘 것)의 평균 ca_dn을 재서 nuc를 고친다:
    PI 없는 핵은 ca_dn ≥ ca_min_dn이면 산(live), 아니면 애매(amb) · PI+는 죽음 그대로, 칼세인도 밝으면 both(겹침).
    반환: 핵이 안 든(어느 핵도 20 % 이상 걸치지 않은 — 세포가 둘로 나뉘면 중심은 다른 조각에 있을 수 있다) 칼세인 물체(번호 지도 lab) 중
    ca_min_dn 이상 · 원본 지름 min_diameter_full_px 이상인 것
    [dict(n, cx · cy · area 원본 px, ca_dn, ho_dn = 그 안 Hoechst 봉우리 — 밝으면 핵이 없는 게 아니라 핵 찾기가 놓친 것)]."""
    t = cfg["nuclei"]["ca_min_dn"]
    has = np.zeros(int(lab.max()) + 1, bool)
    for x, v in zip(nuc, ndi.mean(cal, nl, [x["n"] for x in nuc])):
        x["ca_dn"] = round(float(v), 1)
        x["both"] = x["cls"] == "dead" and x["ca_dn"] >= t
        if x["cls"] == "live" and x["ca_dn"] < t:
            x["cls"] = "amb"
    pair, px = np.unique(nl[nl > 0].astype(np.int64) * len(has) + lab[nl > 0], return_counts=True)  # (핵, 물체)마다 겹친 화소 수
    i, j = np.divmod(pair, len(has))
    has[j[px >= 0.2 * np.bincount(nl.ravel())[i]]] = True
    amin = np.pi * (cfg["classify"]["min_diameter_full_px"] / 2 / H) ** 2
    out = []
    for rp in regionprops(lab, intensity_image=cal):
        dn = round(float(rp.intensity_mean), 1)
        if not has[rp.label] and rp.area >= amin and dn >= t:
            cy, cx = rp.centroid
            out.append(dict(n=int(rp.label), cx=round(cx * H + 0.5, 1), cy=round(cy * H + 0.5, 1), area=int(rp.area * H * H), ca_dn=dn,
                            ho_dn=round(float(ho[rp.coords[:, 0], rp.coords[:, 1]].max()), 1)))
    return out


def assign(B, nuc, MS, cfg, valid=None, pit=None, ca=None):
    """BF 세포(작업 배율 MS 번호 지도 B)에 핵을 붙여 세포 목록을 만든다. 핵 중심이 든 BF 세포의 핵 수:
    1 → 그 판정 · 2 이상 → 핵마다 세포(BF 테두리 공유) · 0 → nonuc. BF 세포 밖 핵 → src nuc(BF가 놓친 세포),
    valid(BF 사진이 덮는 곳, MS 크기)가 거짓인 자리면 src out. 원본 지름 min_diameter_full_px보다 작은 BF 조각은 버린다.
    pit(세는 구덩이 네모 안 = 1, MS 크기)가 있으면 중심이 그 밖인 세포 · 핵은 '네모 밖'(outside)으로만 센다(세포마다 inpit).
    ca(3색, add_calcein이 돌려준 핵 없는 칼세인 물체)가 있으면 '칼세인만'(caonly) 세포로 더한다 — 핵 없는 BF 세포 안이면 그 세포가 칼세인만이 되고
    (핵 안 보임으로 또 세지 않음), 아니면 따로(src ca). 이때만 수에 amb · caonly · both, 세포에 ca(칼세인 물체 번호) · ca_dn · both가 더 든다.
    반환: 세포 목록(id 1부터), 수 dict(live · dead · nonuc · nuc_only · out · outside · multi = 핵 여럿인 BF 세포 · bf_cells —
    BF 세포 수 · 핵 여럿도 네모 안 것만)."""
    rmin = cfg["classify"]["min_diameter_full_px"] * MS / 2
    ids, area = np.unique(B[B > 0], return_counts=True)
    keep = [(int(i), int(a)) for i, a in zip(ids, area) if a >= np.pi * rmin ** 2]
    inside, loose = {i: [] for i, _ in keep}, []
    for x in nuc:
        yy, xx = min(int(x["cy"] * MS), B.shape[0] - 1), min(int(x["cx"] * MS), B.shape[1] - 1)
        i = int(B[yy, xx])
        if i in inside:
            inside[i].append(x)
        else:
            loose.append((x, "out" if valid is not None and not valid[yy, xx] else "nuc"))
    cen = ndi.center_of_mass(np.ones(B.shape), B, [i for i, _ in keep]) if keep else []
    cells, k = [], dict(live=0, dead=0, nonuc=0, nuc_only=0, out=0, outside=0, multi=0, bf_cells=0)
    if ca is not None:
        k.update(amb=0, caonly=0, both=0)
    ca_in, ca_loose = {}, []  # 핵 없는 BF 세포 안의 칼세인 물체 · 나머지
    for o in ca or []:
        i = int(B[min(int(o["cy"] * MS), B.shape[0] - 1), min(int(o["cx"] * MS), B.shape[1] - 1)])
        (ca_in.setdefault(i, []) if i in inside and not inside[i] else ca_loose).append(o)

    def in_pit(x, y):  # 작업 배율 좌표가 세는 네모 안인가(네모가 없으면 늘 참)
        return pit is None or bool(pit[min(int(y), pit.shape[0] - 1), min(int(x), pit.shape[1] - 1)])

    def add(cls, src, x, y, area, bf=0, n=None, o=None):  # n = 핵 · o = 핵 없는 칼세인 물체(3색)
        c = dict(id=len(cells) + 1, cls=cls, src=src, cx_full=round(float(x), 1), cy_full=round(float(y), 1),
                 area_full_px=int(area), bf=bf, nuc=n.get("n", 0) if n else 0,
                 ho=n["ho"] if n else None, pi=n["pi"] if n else None,
                 ho_dn=n.get("ho_dn") if n else None, pi_dn=n.get("pi_dn") if n else None)
        if pit is not None:
            c["inpit"] = in_pit(x * MS, y * MS)
        if ca is not None:
            c.update(ca=o["n"] if o else 0, ca_dn=(n or o or {}).get("ca_dn"), both=bool(n and n["both"]), **({"ho_dn": o["ho_dn"]} if o else {}))
            k["both"] += c["both"] and c.get("inpit", True)
        cells.append(c)
        k[cls if c.get("inpit", True) else "outside"] += 1
        return c.get("inpit", True)

    for (cy, cx), (i, a) in zip(cen, keep):
        ns = sorted(inside[i], key=lambda v: v["cx"])
        if in_pit(cx, cy):  # 셈에 드는 BF 세포(QC 비율용)
            k["bf_cells"] += 1
            k["multi"] += len(ns) > 1
        if not ns and i not in ca_in:
            add("nonuc", "bf", cx / MS, cy / MS, a / MS ** 2, i)
        for o in ca_in.get(i, []):
            add("caonly", "bf", o["cx"], o["cy"], a / MS ** 2 / len(ca_in[i]), i, o=o)
        for x in ns:
            add(x["cls"], "bf", x["cx"], x["cy"], a / MS ** 2 / len(ns), i, x)
    for x, src in loose:
        if add(x["cls"], src, x["cx"], x["cy"], x["area"], 0, x):
            k["nuc_only" if src == "nuc" else "out"] += 1
    for o in ca_loose:
        add("caonly", "ca", o["cx"], o["cy"], o["area"], o=o)
    return cells, k


def process(pair, cfg, out: Path, masks_dir=None) -> dict:
    """Hoechst · PI · BF 세 장(3색이면 칼세인까지 네 장) → 세포 목록 · 검토 그림(out/img). BF 마스크는 out/masks/<Hoechst>_bf.png —
    BF 원래 자리에서 분할하고 번호 지도만 핵 좌표로 옮기므로(옮겨 생긴 빈 곳을 Cellpose가 보지 않게) 이동이 바뀌어도 다시 쓸 수 있다."""
    from .imaging import at_scale, read
    from .pairs import label_of
    from .segment import load_masks, segment_bf

    f, p, b = pair["fl"], pair["pi"], pair["bf"]
    n, MS = cfg["nuclei"], cfg["segment"]["scale"]
    hoi, pii, bfi = read(f["path"]), read(p["path"]), read(b["path"])
    ho, pi = signal_map(hoi[..., 0]), signal_map(pii[..., 2])
    (px, py), pk = pi_shift(pi, ho, cfg)
    pi_ok = pk >= n["pi_min_corr"]
    if not pi_ok:
        px, py = n["pi_fallback_px"]
    pa = _move(pi, (px, py))
    nuc, nl = find_nuclei(ho, pa, cfg)
    nucmap, only, cal, cl, extra = np.maximum(ho, pa), None, None, None, {}
    if "ca" in pair:  # 3색: 칼세인을 Hoechst에 맞춰(PI와 같은 방법) 판정 · BF 정렬에 쓴다
        cai = read(pair["ca"]["path"])
        cal = signal_map(cai[..., 1])
        ca_px, ca_pk = pi_shift(cal, ho, cfg)
        ca_ok = ca_pk >= n["pi_min_corr"]
        ca_px = ca_px if ca_ok else (0.0, 0.0)
        cal, cl = _move(cal, ca_px), ca_labels(cai, ho.shape, ca_px)
        only = add_calcein(nuc, nl, cal, cl, ho, cfg)
        nucmap = np.maximum(nucmap, cal) if ca_ok else nucmap  # 못 맞춘 칼세인을 넣으면 BF가 칼세인 사진 자리로 끌려간다(네모까지)
        extra = dict(ca_tag=pair["ca"]["tag"], ca_file=pair["ca"]["rel"], ca_exposure=pair["ca"]["exposure"], ca_iso=pair["ca"].get("iso"), ca_corr=round(float(ca_pk), 2),
                     ca_shift=[round(float(v), 1) for v in ca_px], ca_ok=bool(ca_ok))
    (tx, ty), ratio = bf_shift(bfi[..., 1], nucmap, cfg)
    g = bfi[..., 1].astype(np.float32)
    bs = at_scale(g, MS)
    got = load_masks(Path(masks_dir), f["tag"], bs.shape, ("bf",)) if masks_dir else None
    B0, msrc = (got[0], f"저장된 BF 마스크 재사용({masks_dir})") if got else (segment_bf(bs, cfg).astype(np.int32), "새로 분할(Cellpose, BF만)")
    (out / "masks").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "masks" / f"{f['tag']}_bf.png"), B0.astype(np.uint16))
    B = cv2.warpAffine(B0.astype(np.float32), np.float32([[1, 0, tx * MS], [0, 1, ty * MS]]), (bs.shape[1], bs.shape[0]),
                       flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.int32)
    Hf, Wf = hoi.shape[:2]
    yy, xx = (np.arange(B.shape[0]) + 0.5) / MS, (np.arange(B.shape[1]) + 0.5) / MS
    valid = ((yy >= ty) & (yy < Hf + ty))[:, None] & ((xx >= tx) & (xx < Wf + tx))[None, :]  # BF 사진이 덮는 곳(작업 배율)
    pit, P = find_pit(g, cfg), None  # BF 원래 자리의 구덩이 벽 선
    if pit:
        q = np.float32(pit["corners"]) + np.float32([tx, ty])  # 핵 좌표로
        side = float(np.linalg.norm(q - np.roll(q, -1, 0), axis=1).mean())
        band = cfg["classify"]["edge_band_full_px"]  # 칼세인 홈 가장자리 띠와 같은 폭
        inner = q.mean(0) + (q - q.mean(0)) * (1 - 2 * band / side)  # 벽 선에서 band만큼 안쪽 = 세는 곳
        P = np.zeros(B.shape, np.uint8)
        cv2.fillPoly(P, [np.round(inner * MS).astype(np.int32)], 1)  # 형광 사진 밖은 잘림
        pit.update(corners=q.astype(float).round(1).tolist(), inner=inner.astype(float).round(1).tolist(), side=int(round(side)), band=band,
                   in_frame=min(100.0, round(100 * float(P.sum()) / max(cv2.contourArea(inner * MS), 1.0), 1)))
    cells, k = assign(B, nuc, MS, cfg, valid, P, only)
    k["viab"] = _viab(k["live"], k["dead"])
    if only is not None:  # Hoechst · PI만 봤을 때의 생존율 — 애매도 산
        k["viab_ho"] = _viab(k["live"] + k["amb"], k["dead"])
    b_full = cv2.warpAffine(g, np.float32([[1, 0, tx], [0, 1, ty]]), (Wf, Hf), borderMode=cv2.BORDER_CONSTANT, borderValue=float(np.median(g)))
    imgs = render(ho, pa, b_full, B, nl, nuc, cells, cfg["output"]["overlay_scale"], pit["inner"] if pit else None, cal, cl)
    (out / "img").mkdir(parents=True, exist_ok=True)
    q = [cv2.IMWRITE_JPEG_QUALITY, int(cfg["output"].get("jpeg_quality", 82))]
    for what, im in zip(("FL", "BF", "HO", "PI", "CA"), imgs):  # 두 색이면 앞 둘만
        cv2.imwrite(str(out / "img" / f"{f['tag']}_{what}.jpg"), im, q)
    sat = max(float((hoi[..., 0] >= 250).mean()), float((pii[..., 2] >= 250).mean()), float((cai[..., 1] >= 250).mean()) if extra else 0.0)
    r = dict(mode="nuclei", tag=f["tag"], pi_tag=p["tag"], bf_tag=b["tag"], label=label_of(f), fl_file=f["rel"], pi_file=p["rel"],
             bf_file=b["rel"], exposure=f["exposure"], pi_exposure=p["exposure"], sat_pct=round(100 * sat, 2),
             pi_shift=[round(float(px), 1), round(float(py), 1)], pi_corr=round(float(pk), 2), pi_ok=bool(pi_ok),
             shift=[int(round(tx)), int(round(ty))], bf_ratio=round(float(ratio), 2), masks=msrc, full_shape=[Hf, Wf],
             ms_shape=list(B.shape), scale=MS, cells=cells, counts=k, nuclei=len(nuc), pit=pit, w=imgs[0].shape[1], h=imgs[0].shape[0], **extra)
    r["qc"] = qc(r, cfg)
    return r


def _viab(live, dead):
    return round(100 * live / (live + dead), 1) if live + dead else None


def render(ho, pa, b_full, B, nl, nuc, cells, scale=0.4, inner=None, cal=None, cl=None):
    """검토 그림 2장 — 형광 합성(배경 뺀 Hoechst 파랑 + 맞춘 PI 빨강) · BF(핵 좌표로 옮김). 같은 테두리:
    하늘 = BF 세포(센 것), 초록 = 산 핵, 노랑 = 죽은 핵 · 숫자 = 세포 번호. ho · pa · nl은 반 크기, B는 작업 배율.
    inner(세는 구덩이 네모 꼭짓점, 원본 px)가 있으면 주황 선으로 긋고, 그 밖 세포는 회색 테두리 · 번호 없음.
    cal(맞춘 칼세인) · cl(칼세인 물체 번호 지도)이 있으면(3색) 합성에 칼세인 초록을 더하고 애매 흰 · 겹침 자홍 · 칼세인만 연보라(칼세인 물체 테두리),
    합성의 BF 테두리는 핵 안 보임 세포만. 그리고 Hoechst · PI · 칼세인 한 채널씩(주황 선만) 세 장을 더 준다(검토 화면 '한번에')."""
    Hf, Wf = b_full.shape
    oh, ow = int(round(Hf * scale)), int(round(Wf * scale))

    def disp(a):
        v = cv2.resize(a, (ow, oh), interpolation=cv2.INTER_AREA)
        return np.clip(v / max(float(np.percentile(v, 99.8)), 10.0) * 255, 0, 255).astype(np.uint8)

    chan = [disp(ho), np.zeros((oh, ow), np.uint8) if cal is None else disp(cal), disp(pa)]
    flv = np.dstack(chan)
    bv = cv2.resize(b_full, (ow, oh), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(bv, [1, 99])
    bfv = cv2.cvtColor(np.clip((bv - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    Lb = cv2.resize(B.astype(np.float32), (ow, oh), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    kept = np.zeros(int(B.max()) + 1, np.uint8)  # BF 세포: 1 = 네모 밖 · 2 = 셈
    for c in cells:
        if c["bf"]:
            kept[c["bf"]] = max(kept[c["bf"]], 2 if c.get("inpit", True) else 1)
    edge = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0  # noqa: E731
    bdb = edge(find_boundaries(Lb, mode="inner") & (kept[Lb] > 0))
    Ln = cv2.resize(nl.astype(np.float32), (ow, oh), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    bdn = edge(find_boundaries(Ln, mode="inner"))
    cmap = np.zeros((int(nl.max()) + 1, 3), np.uint8)
    for x in nuc:
        cmap[x["n"]] = COL["both" if x.get("both") else x["cls"]]
    for c in cells:
        if c["nuc"] and not c.get("inpit", True):
            cmap[c["nuc"]] = COL["outside"]
    bcol = np.uint8([(0, 0, 0), COL["outside"], COL["nonuc"]])
    bdf, bdc = bdb, np.zeros((oh, ow), bool)  # 합성의 BF 테두리 · 칼세인만 테두리(3색)
    if cal is not None:
        bare = np.zeros(len(kept), bool)
        ccol = np.zeros((int(cl.max()) + 1, 3), np.uint8)
        for c in cells:
            bare[c["bf"]] |= c["cls"] == "nonuc" and c.get("inpit", True)
            if c["ca"]:
                ccol[c["ca"]] = COL["caonly" if c.get("inpit", True) else "outside"]
        bdf = edge(find_boundaries(Lb, mode="inner") & bare[Lb])
        Lc = cv2.resize(cl.astype(np.float32), (ow, oh), interpolation=cv2.INTER_NEAREST).astype(np.int32)
        bdc = edge(find_boundaries(Lc, mode="inner") & ccol[Lc].any(-1))
    outs = []
    for base, bd in ((flv, bdf), (bfv, bdb)):
        base[bd] = bcol[kept[Lb[bd]]]
        if bdc.any():
            base[bdc] = ccol[Lc[bdc]]
        base[bdn] = cmap[Ln[bdn]]
        if inner is not None:
            cv2.polylines(base, [np.round(np.float32(inner) * scale).astype(np.int32)], True, COL["pit"], 2, cv2.LINE_AA)
        for c in cells:
            if not c.get("inpit", True):
                continue  # 네모 밖은 번호 없이(회색 테두리만)
            x, y = int(c["cx_full"] * scale), int(c["cy_full"] * scale)
            cv2.putText(base, str(c["id"]), (x - 6, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(base, str(c["id"]), (x - 6, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        outs.append(base)
    if cal is not None:
        for i in (0, 2, 1):  # Hoechst · PI · 칼세인
            one = np.dstack([c if j == i else np.zeros_like(c) for j, c in enumerate(chan)])
            if inner is not None:
                cv2.polylines(one, [np.round(np.float32(inner) * scale).astype(np.int32)], True, COL["pit"], 2, cv2.LINE_AA)
            outs.append(one)
    return outs


def qc(r, cfg) -> list[str]:
    """경고만(개수는 그대로): 구덩이 네모 못 찾음 · 벽 한 변 흐릿 · 네모 일부가 형광 사진 밖 · BF ↔ 핵 정렬이 모호 ·
    BF 세포 대부분이 핵 안 보임 · 형광 포화 · (3색) 칼세인 정렬이 모호 · PI는 기본 이동인데 칼세인이 크게 어긋남 ·
    칼세인 노출 × ISO가 문턱을 정한 사진과 다름."""
    n, k, w, p = cfg["nuclei"], r["counts"], [], r["pit"]
    if p is None:
        w.append("구덩이 네모를 BF에서 못 찾음(벽 둘 이상 흐릿) — 사진 전체를 셈")
    else:
        weak = [s for s, f in zip(("왼", "오른", "위", "아래"), p["fit"]) if f < n["pit_min_fit"]]
        if weak:
            w.append(f"구덩이 {' · '.join(weak)} 벽이 흐릿함 — 주황 선이 벽에 맞는지 확인")
        if p["in_frame"] < 99:
            w.append(f"구덩이 네모의 {p['in_frame']} %만 형광 사진 안 — 이 구덩이는 일부만 셈")
    if r["bf_ratio"] < n["bf_min_ratio"]:
        w.append(f"BF ↔ 핵 정렬 모호(봉우리 비 {r['bf_ratio']} < {n['bf_min_ratio']}) — BF 세포 · 핵 짝 · 구덩이 네모 자리가 틀렸을 수 있음")
    lone = len({c["bf"] for c in r["cells"] if c["cls"] == "caonly" and c["bf"] and c.get("inpit", True)})  # '칼세인만'이 된 BF 세포도 핵은 없다
    bare = k["nonuc"] + lone
    if k["bf_cells"] and bare / k["bf_cells"] >= n["max_nonuc_frac"]:
        w.append(f"BF 세포 {k['bf_cells']}개 중 핵 안 보임 {bare}개" + (f"(칼세인만 {lone} 포함)" if lone else "") + f"(≥ {int(n['max_nonuc_frac'] * 100)} %)")
    if r["sat_pct"] > cfg["qc"]["max_sat_pct"]:
        w.append(f"형광 포화 {r['sat_pct']} % > {cfg['qc']['max_sat_pct']} %")
    if "ca_tag" in r:
        x, y = r["ca_shift"]
        e, iso, e0, iso0 = r["ca_exposure"], r.get("ca_iso"), n["ca_exposure_s"], n["ca_iso"]
        if abs((e or e0) / e0 * (iso or iso0) / iso0 - 1) > 0.1:  # 모르는 값은 같다고 본다
            shot = " · ".join([f"{e} s"] * bool(e) + [f"ISO {iso}"] * bool(iso))
            w.append(f"칼세인 노출 {shot} — 산 · 애매 문턱({n['ca_min_dn']} DN)은 {e0} s · ISO {iso0} 사진에서 정함, 안 맞을 수 있음")
        if not r["ca_ok"]:
            w.append(f"칼세인 ↔ Hoechst 정렬 모호(상관 봉우리 {r['ca_corr']} < {n['pi_min_corr']}) — 옮기지 않음, 산 · 애매 · 겹침 · 칼세인만을 믿지 말 것(죽음 · Hoechst·PI 생존율은 칼세인과 상관없음)")
        elif not r["pi_ok"] and np.hypot(x, y) > n["ca_warn_shift_px"]:
            w.append(f"칼세인이 Hoechst와 {x:+.1f}, {y:+.1f} px 어긋났는데 PI는 기본 이동 — PI도 그만큼 어긋났을 수 있음(죽음 · 겹침 확인)")
    return w


def notes(r) -> list[str]:
    """검토 화면의 사진별 설명(글자 그대로 — 화면에 넣기 전에 escape)."""
    k, (px, py), (tx, ty) = r["counts"], r["pi_shift"], r["shift"]
    viab = f"{k['viab']} %" if k["viab"] is not None else "-"
    p = r.get("pit")
    pit = ([] if "pit" not in r else  # 네모 기능(2026-11-26) 전 결과엔 없음
           [f"구덩이 네모 안만 셈(주황 선 = 벽 선에서 {p['band']} px 안쪽, 한 변 약 {p['side']} px): 네모 밖 · 벽 띠 {k['outside']}개는 셈 밖(회색)"]
           if p else ["구덩이 네모를 못 찾아 사진 전체를 셈"])
    if "ca_tag" in r:
        where = "네모 안 " if p else ""
        count = [f"{where}핵 {k['live'] + k['amb'] + k['dead']}개 = 산(칼세인+) {k['live']} + 애매(PI · 칼세인 없음) {k['amb']} + 죽음(PI+) {k['dead']}",
                 f"생존율 3색 {viab}(산 ÷ (산 + 죽음), 애매는 셈 밖) · Hoechst · PI만 보면 {k['viab_ho']} %(애매도 산)" if k["viab_ho"] is not None
                 else "핵 없음",
                 f"겹침(PI+인데 칼세인도 밝음, 죽음에 포함) {k['both']} · 칼세인만(핵 없는 칼세인, 산 후보 — 셈 밖) {k['caonly']}",
                 f"칼세인 {r['ca_tag']}" + (f"({r['ca_exposure']} s)" if r["ca_exposure"] else "") + ": " + (f"Hoechst에 맞춰 {r['ca_shift'][0]:+.1f}, {r['ca_shift'][1]:+.1f} px 옮김(상관 봉우리 {r['ca_corr']})"
                                            if r["ca_ok"] else f"옮기지 않음(상관 봉우리 {r['ca_corr']} 낮음)")]
    else:
        count = [f"네모 안 핵 {k['live'] + k['dead']}개 = 산 {k['live']} + 죽음(PI+) {k['dead']} · 생존율 {viab}" if p else
                 f"핵 {r['nuclei']}개 = 산 {k['live']} + 죽음(PI+) {k['dead']} · 생존율 {viab}"]
    return [*(f"⚠ {q}" for q in r.get("qc", [])), *pit, *count,
            f"BF 세포 {k['bf_cells']}개: 핵 안 보임 {k['nonuc']}(생존율 밖) · 핵 여럿 {k['multi']} · BF가 놓친 핵 {k['nuc_only']} · BF 사진 밖 핵 {k['out']}",
            f"PI {r['pi_tag']}: Hoechst에 맞춰 {px:+.1f}, {py:+.1f} px 옮김(" +
            (f"상관 봉우리 {r['pi_corr']})" if r["pi_ok"] else f"상관 봉우리 {r['pi_corr']} 낮아 기본값)"),
            f"같은 자리 BF {r['bf_tag']}: 핵 좌표로 {tx:+d}, {ty:+d} px 옮김(봉우리 비 {r['bf_ratio']})",
            f"원본: Hoechst {r['fl_file']} · PI {r['pi_file']} · " + (f"칼세인 {r['ca_file']} · " if "ca_tag" in r else "") +
            f"BF {r['bf_file']} · 분할 {r.get('masks', '')}"]


def view_data(title, results, cfg, app=None, version=None, method=None) -> dict:
    """검토 화면(viewer_template) 데이터 — 칼세인 판(report.viewer_html)과 같은 틀, 칸 · 합계 · 범례만 핵 모드.
    3색 자리가 하나라도 있으면 칸이 3색(산 · 죽음 · 애매 · 겹침 · 칼세인만 · 생존율 두 기준)이고 합계 줄 · '한번에' 네 칸 그림이 더 든다.
    그 안의 칼세인 없는 자리는 산 · 3색 칸을 '-'로, 합계에서 뺀다(산에 애매가 섞인 값 — 그 자리 설명에는 적힌다)."""
    three = [r for r in results if "ca_tag" in r]
    images = []
    for r in results:
        k = r["counts"]
        e, ep = r.get("exposure"), r.get("pi_exposure")
        exp = "-" if not e else (f"{e} s" if ep in (None, e) else f"Ho {e} · PI {ep} s")
        images.append(dict(id=r["tag"], chip=escape(r["label"]), exposure=exp, sat=r["sat_pct"], counts=k, qc=r.get("qc", []),
                           shift=f"{r['shift'][0]:+.0f}, {r['shift'][1]:+.0f}", w=r["w"], h=r["h"], full_w=r["full_shape"][1],
                           fl=f"img/{r['tag']}_FL.jpg", bf=f"img/{r['tag']}_BF.jpg", notes=[escape(x) for x in notes(r)],
                           main=f"생존 {k['viab']}%" if k["viab"] is not None else "애매만" if k.get("amb") else "핵 없음"))
        if "ca_tag" in r:
            images[-1].update({x: f"img/{r['tag']}_{x.upper()}.jpg" for x in ("ho", "pi", "ca")}, view=_pit_view(r),
                              counts={**k, "viab": _pct(k["viab"]), "viab_ho": _pct(k["viab_ho"])})
        elif three:
            images[-1].update(counts={**k, "viab_ho": _pct(k["viab"]), **dict.fromkeys(("live", "viab", "amb", "both", "caonly"), "-")}, main="칼세인 없음")
    if three:
        return dict(images=images, title=title, app=app, nofix=True, **_view3(three, len(results) - len(three), cfg, app, title, version, method))
    t = {x: sum(r["counts"].get(x, 0) for r in results) for x in ("live", "dead", "nonuc", "nuc_only", "outside")}
    viab = f"{100 * t['live'] / (t['live'] + t['dead']):.1f} %" if t["live"] + t["dead"] else "-"
    n, s = cfg["nuclei"], cfg["segment"]
    pit = any("pit" in r for r in results)  # 구덩이 네모 기능(2026-11-26) 뒤 결과 — 예전 결과엔 '네모 밖' 칸을 안 띄운다
    return dict(images=images, title=title, app=app, nofix=True,  # 보정은 아직 칼세인만(검토 뒤 정함) — 메모만
                kinds=[["live", "산", "live"], ["dead", "죽음(PI+)", "dead"], ["viab", "생존율 %", ""],
                       ["nonuc", "핵 안 보임(BF만)", "nonuc"], ["nuc_only", "BF가 놓친 핵", ""]] + ([["outside", "네모 밖(셈 밖)", "out"]] if pit else []),
                totals=[[t["live"], "산 세포"], [t["dead"], "죽은 세포(PI+)"], [viab, "생존율"],
                        [t["nonuc"], "핵 안 보임(BF만) — 생존율 밖"], [t["nuc_only"], "BF가 놓친 핵 — 산 · 죽음에 포함"]]
                + ([[t["outside"], "구덩이 네모 밖 · 벽 띠 — 셈 밖"]] if pit else []),
                legend=[["live", "산 핵(Hoechst만)"], ["dead", "죽은 핵(PI+)"], ["nonuc", "BF 세포 테두리 — 안에 핵이 없으면 '핵 안 보임'(따로)"]]
                + ([["out", "네모 밖(셈 밖)"], ["edge", "주황 선 = 세는 구덩이 네모(벽 띠 안쪽)"]] if pit else []),
                fl_label="형광 (Hoechst 파랑 + PI 빨강)",
                subtitle=(f"{title}: 같은 자리 BF로 세포를 나누고(Cellpose-SAM, BF만), Hoechst(모든 핵) · PI(죽은 핵)로 산 · 죽은 세포를 "
                          "판정했습니다 — 임시 핵 모드(검증 전). 핵 테두리(초록 · 노랑)와 BF 세포 테두리(하늘)가 맞게 잡혔는지 확대해 보세요."
                          + (" 구덩이 네모(주황 선) 안 세포만 셉니다 — 회색은 네모 밖(셈 밖)." if pit else "")
                          + (" 틀린 번호 · 놓친 곳은 사진마다 메모에 적어 두세요(결과 폴더의 검토메모.json, 핵 모드는 아직 보정 없음)."
                             if app else " (보기 전용)")),
                method=(f"cellcount {version or __version__} · {method or NUC_METHOD}. 핵: Hoechst · PI 핵 크기 띠 지도가 잡음의 {n['fg_z']}배를 넘고 "
                        f"{n['min_dn']} DN보다 밝은 곳 → 자기 봉우리의 {int(n['core_frac'] * 100)} % 이상만, 지름 {n['min_diameter_px']} px 미만 · "
                        f"긴 축/짧은 축 > {n['max_elongation']} 버림. 죽음 = 핵 안 PI가 잡음의 {n['pi_z']}배 이상이고 {n['min_dn']} DN 이상. "
                        f"PI는 Hoechst에 맞춰 옮김(상관 봉우리 < {n['pi_min_corr']}이면 기본 {n['pi_fallback_px']} px), BF는 핵 지도에 맞춰 옮김. "
                        f"BF 세포: Cellpose-SAM(BF만), 배율 {s['scale']}, 원본 지름 {cfg['classify']['min_diameter_full_px']} px 미만 버림. "
                        + (f"구덩이 네모: BF의 밝고 가는 벽 선 네 변(변마다 직선) → 벽 선에서 {cfg['classify']['edge_band_full_px']} px"
                           "(칼세인 홈 가장자리 띠와 같은 폭) 안쪽에 중심이 든 세포만 셈, 네모를 못 찾은 사진은 사진 전체." if pit else "사진 전체를 셈.")))


def _pct(v, unit=""):
    """3색 표의 생존율 — 자릿수를 맞춘다(61.0, 없으면 '-')."""
    return "-" if v is None else f"{v:.1f}{unit}"


def _pit_view(r):
    """'한번에' 네 칸이 처음 보여 줄 곳(그림 px [x, y, w, h]) — 구덩이 네모와 그 둘레 조금, 네모를 못 찾았으면 사진 전체."""
    if not r.get("pit"):
        return [0, 0, r["w"], r["h"]]
    q = np.float32(r["pit"]["inner"]) * r["w"] / r["full_shape"][1]
    m = 0.02 * float(np.ptp(q[:, 0]))
    (x0, y0), (x1, y1) = np.maximum(q.min(0) - m, 0), np.minimum(q.max(0) + m, [r["w"], r["h"]])
    if min(x1 - x0, y1 - y0) < 100:  # 네모가 (거의) 사진 밖 — 정렬이 틀린 자리
        return [0, 0, r["w"], r["h"]]
    return [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]


def _view3(three, without, cfg, app, title, version, method) -> dict:
    """3색 결과의 검토 화면 칸 · 합계 · 범례 · 설명(three = 칼세인까지 찍은 자리들, without = 칼세인 없는 자리 수)."""
    t = {x: sum(r["counts"][x] for r in three) for x in ("live", "dead", "amb", "both", "caonly", "nonuc", "nuc_only", "outside")}
    t.update(viab=_viab(t["live"], t["dead"]), viab_ho=_viab(t["live"] + t["amb"], t["dead"]))
    kinds = [["live", "산\n(칼세인+)", "live"], ["dead", "죽음\n(PI+)", "dead"], ["viab", "생존율 %\n3색", ""], ["amb", "애매\n(셈 밖)", "amb"],
             ["viab_ho", "생존율 %\nHoechst·PI", ""], ["both", "겹침\n(죽음 중)", "both"], ["caonly", "칼세인만\n(셈 밖)", "caonly"],
             ["nonuc", "핵 안 보임\n(BF만)", ""], ["nuc_only", "BF가\n놓친 핵", ""], ["outside", "네모 밖\n(셈 밖)", ""]]  # \n = 표 머리글 줄 바꿈
    n = cfg["nuclei"]
    return dict(
        kinds=kinds, sum=[_pct(t[k]) if k.startswith("viab") else t[k] for k, *_ in kinds],
        totals=[[t["live"], "산(칼세인+ · PI 없음)"], [t["dead"], "죽음(PI+)"], [_pct(t["viab"], " %"), "생존율 — 3색"],
                [_pct(t["viab_ho"], " %"), "생존율 — Hoechst · PI만(애매도 산)"], [t["amb"], "애매(PI · 칼세인 없음) — 3색 셈 밖"],
                [t["both"], "겹침(PI+인데 칼세인+) — 죽음에 포함"], [t["caonly"], "칼세인만(핵 없음) — 산 후보, 셈 밖"],
                [t["nonuc"], "핵 안 보임(BF만) — 셈 밖"], [t["outside"], "구덩이 네모 밖 · 벽 띠 — 셈 밖"]],
        legend=[["live", "산 핵(칼세인+ · PI 없음)"], ["dead", "죽은 핵(PI+)"], ["both", "겹침 — PI+인데 칼세인도 밝음(죽음으로 셈)"],
                ["amb", "애매 — Hoechst만(셈 밖)"], ["caonly", "칼세인만 — 핵 없는 칼세인(산 후보, 셈 밖)"],
                ["nonuc", "BF 세포 테두리(합성에는 '핵 안 보임'만)"], ["out", "네모 밖(셈 밖)"], ["edge", "주황 선 = 세는 구덩이 네모(벽 띠 안쪽)"]],
        fl_label="합성 (Hoechst 파랑 + 칼세인 초록 + PI 빨강)",
        subtitle=(f"{title}: 같은 자리 BF · Hoechst(모든 핵) · PI(죽은 핵) · 칼세인(살아 있는 세포질)을 맞춰 핵마다 판정했습니다 — 임시 핵 모드 3색(검증 전). "
                  "[한번에]를 누르면 Hoechst · PI · 칼세인 · 합성 네 칸이 같이 확대 · 이동합니다. 구덩이 네모(주황 선) 안만 셉니다 — 회색은 네모 밖."
                  + (f" 칼세인 사진이 없는 자리 {without}곳은 Hoechst · PI만으로 판정했고 위 합계에 넣지 않았습니다." if without else "")
                  + (" 틀린 번호 · 놓친 곳은 사진마다 메모에 적어 두세요(결과 폴더의 검토메모.json, 핵 모드는 아직 보정 없음)."
                     if app else " (보기 전용)")),
        method=(f"cellcount {version or __version__} · {method or NUC_METHOD3}. 핵 · PI · BF 세포 · 구덩이 네모는 Hoechst · PI 핵 모드와 같은 값(핵 후보 잡음의 "
                f"{n['fg_z']}배 · {n['min_dn']} DN, PI+ 잡음의 {n['pi_z']}배 · {n['min_dn']} DN). 칼세인+ = 핵 안 칼세인 평균(배경 뺀 밝기) {n['ca_min_dn']} DN 이상, "
                f"칼세인만 = 핵이 안 든(어느 핵도 20 % 이상 걸치지 않은) 칼세인 물체(형광만 나누기) 중 {n['ca_min_dn']} DN 이상 · 원본 지름 {cfg['classify']['min_diameter_full_px']} px 이상. "
                f"칼세인은 Hoechst에 맞춰 옮기고 BF 정렬에도 씁니다(상관 봉우리 < {n['pi_min_corr']}이면 옮기지도, BF 정렬에 쓰지도 않음). "
                "생존율 3색 = 산 ÷ (산 + 죽음), Hoechst · PI = (산 + 애매) ÷ (산 + 애매 + 죽음)."))


def write_cells_csv(path: Path, results: list[dict]):
    three = any("ca_tag" in r for r in results)  # 3색 결과에만 칼세인 칸이 더 든다
    t = lambda *x: x if three else ()  # noqa: E731
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["사진(Hoechst)", "같은자리PI", *t("같은자리칼세인"), "같은자리BF", "자리", "세포번호", "중심x_원본px", "중심y_원본px", "넓이_원본px2",
                    "판정", "출처", "BF세포번호", "Hoechst_z", "PI_z", "Hoechst_DN", "PI_DN", *t("칼세인_DN", "겹침"), "네모안"])
        for r in results:
            for c in r["cells"]:
                cls = "산(칼세인+)" if c["cls"] == "live" and "ca_tag" in r else CLS_KO[c["cls"]]
                w.writerow([r["tag"], r["pi_tag"], *t(r.get("ca_tag", "")), r["bf_tag"], r["label"], c["id"], c["cx_full"], c["cy_full"], c["area_full_px"],
                            cls, SRC_KO[c["src"]], c["bf"] or "", c["ho"], c["pi"], c.get("ho_dn"), c.get("pi_dn"),
                            *t(c.get("ca_dn"), "예" if c.get("both") else ""),
                            {True: "예", False: "아니오"}.get(c.get("inpit"), "")])  # 네모를 못 찾은 사진은 빈칸(사진 전체를 셈)


def write_summary_csv(path: Path, results: list[dict]):
    """자리(사진)마다 한 줄. 3색 결과에는 칼세인 칸이 더 들고 '생존율_%' 대신 두 기준이 나란히 든다 —
    그 안의 칼세인 없는 자리는 3색 칸을 비운다(산세포에 애매가 섞인 값이라 3색 생존율도 빈칸)."""
    three = any("ca_tag" in r for r in results)
    t = lambda *x: x if three else ()  # noqa: E731
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["사진(Hoechst)", "같은자리PI", *t("같은자리칼세인"), "같은자리BF", "자리", "Hoechst노출_s", "PI노출_s", *t("칼세인노출_s"), "포화_%",
                    "산세포", "죽은세포", *(t("애매", "칼세인만", "겹침", "생존율_3색_%", "생존율_Hoechst·PI_%") or ("생존율_%",)),
                    "핵안보임_BF만", "BF가놓친핵", "BF사진밖핵", "네모밖", "핵여럿BF세포", "BF세포", "PI이동_x_px", "PI이동_y_px", "PI이동_기본값",
                    *t("칼세인이동_x_px", "칼세인이동_y_px", "칼세인정렬_봉우리"),
                    "BF이동_x_px", "BF이동_y_px", "BF정렬_봉우리비", "QC경고", "방법"])
        for r in results:
            k, ca = r["counts"], "ca_tag" in r
            viab = (k["viab"], k["viab_ho"]) if ca else (*t(""), k["viab"])
            w.writerow([r["tag"], r["pi_tag"], *t(r.get("ca_tag", "")), r["bf_tag"], r["label"], r["exposure"], r["pi_exposure"],
                        *t(r.get("ca_exposure", "")), r["sat_pct"], k["live"], k["dead"],
                        *t(k.get("amb", ""), k.get("caonly", ""), k.get("both", "")), *viab,
                        k["nonuc"], k["nuc_only"], k["out"], k["outside"], k["multi"], k["bf_cells"], *r["pi_shift"], "" if r["pi_ok"] else "예",
                        *t(*r.get("ca_shift", ("", "")), r.get("ca_corr", "")),
                        *r["shift"], r["bf_ratio"], " · ".join(r.get("qc", [])), f"cellcount {__version__} · {NUC_METHOD3 if ca else NUC_METHOD}"])
