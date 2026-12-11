"""OpenCV 파일 함수는 윈도우의 한글 경로를 열지 못한다. 바이트로 읽고 쓰게 바꾼다(픽셀 · 저장 내용은 같다)."""
from pathlib import Path

import cv2
import numpy as np


def imread(path, flags=cv2.IMREAD_COLOR):
    try:
        data = np.fromfile(str(path), np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, flags) if data.size else None


def imwrite(path, img, params=()):
    ok, buf = cv2.imencode(Path(path).suffix, img, list(params))
    if ok:
        buf.tofile(str(path))
    return ok


cv2.imread, cv2.imwrite = imread, imwrite
