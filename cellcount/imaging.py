"""사진 읽기 · BF를 FL 좌표로 맞추기 · 배율 바꾸기."""
import cv2
import numpy as np
from scipy import ndimage as ndi


def read(path):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(f"읽기 실패: {path}")
    return im


def at_scale(x: np.ndarray, scale: float) -> np.ndarray:
    return cv2.resize(x, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def register(fl: np.ndarray, bf: np.ndarray, S: float = 0.5, search: int = 24):
    """BF를 FL에 맞출 이동(원본 px). 국소 대비 지도끼리 상관이 가장 큰 정수 이동을 찾는다.
    반환: (tx, ty) 원본 px, (이동 전 상관, 이동 후 상관)."""
    g = at_scale(fl[..., 1].astype(np.float32), S)
    b = at_scale(bf[..., 1].astype(np.float32), S)

    def lc(x):
        x = x - cv2.GaussianBlur(x, (0, 0), 20)
        return np.sqrt(cv2.GaussianBlur(x * x, (0, 0), 3))

    a = lc(b)
    f = g - cv2.GaussianBlur(g, (0, 0), 20)
    f = cv2.GaussianBlur(f, (0, 0), 3)
    a2 = at_scale(a, 0.5)
    f2 = at_scale(f, 0.5)
    m = search + 2
    F = np.ascontiguousarray(f2[m:-m, m:-m])
    # 정규화 상관(TM_CCOEFF_NORMED): BF를 (tx, ty)만큼 옮겼을 때 FL(y, x)와 맞닿는 BF 화소 = BF(y - ty, x - tx)
    R = cv2.matchTemplate(np.ascontiguousarray(a2), F, cv2.TM_CCOEFF_NORMED)
    best = (-9.0, 0, 0)
    for ty in range(-search, search + 1):
        for tx in range(-search, search + 1):
            c = float(R[m - ty, m - tx])
            if c > best[0]:
                best = (c, tx, ty)
    c0 = float(R[m, m])
    return (best[1] * 2 / S, best[2] * 2 / S), (round(c0, 3), round(best[0], 3))


def shift_bf(bf: np.ndarray, shift) -> np.ndarray:
    """BF 녹색 채널(float32, 원본 크기)을 FL 좌표로 옮긴다."""
    b = bf[..., 1].astype(np.float32)
    H, W = b.shape
    return cv2.warpAffine(b, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (W, H), borderMode=cv2.BORDER_REFLECT)


def background(img: np.ndarray, frac=0.25, size=31, pct=10, blur=6) -> np.ndarray:
    """어두운 쪽(10 백분위) 배경. 칼세인 세기 판정에 쓴다."""
    h = cv2.resize(img, None, fx=frac, fy=frac, interpolation=cv2.INTER_AREA)
    b = ndi.percentile_filter(h, pct, size=size)
    return cv2.GaussianBlur(cv2.resize(b, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR), (0, 0), blur)
