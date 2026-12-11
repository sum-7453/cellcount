"""Cellpose-SAM 분할.
입력은 작업 배율(기본 0.3)로 줄인 FL 녹색 · BF 녹색(FL 좌표로 옮긴 것).
  bffl = [FL, BF] 두 채널 → 주 분할(세포 하나하나)
  bf   = BF만            → 칼세인 없는 세포 후보('BF에만', 참고)
  fl   = FL만            → 형광만 분할(보충) 물체 안의 붙은 세포 나누기용([supplement] split_cellpose_fl일 때만)
BF는 큰 가우시안으로 조명 얼룩만 뺀다. 결과는 16비트 PNG로 저장해 다시 돌릴 때 재사용할 수 있다.
"""
from pathlib import Path

import cv2
import numpy as np

_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        try:
            from cellpose import models  # 새로 분할할 때만 필요
        except ImportError as e:
            raise SystemExit("Cellpose가 없습니다. --masks로 저장된 분할을 쓰거나 requirements-full.txt를 설치하세요.") from e
        _MODEL = models.CellposeModel(gpu=True)
    return _MODEL


def flatten_bf(b: np.ndarray, sigma_at_03: float, scale: float) -> np.ndarray:
    return b - cv2.GaussianBlur(b, (0, 0), sigma_at_03 * scale / 0.3) + float(b.mean())


def segment(g: np.ndarray, b: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    s = cfg["segment"]
    bflat = flatten_bf(b, s["bf_flatten_sigma"], s["scale"])
    m = model()
    kw = dict(cellprob_threshold=s["cellprob"], flow_threshold=s["flow"], normalize=True)
    bffl, _, _ = m.eval(np.stack([g, bflat], axis=-1), channel_axis=-1, **kw)
    bfo, _, _ = m.eval(bflat, channel_axis=None, **kw)
    return np.asarray(bffl).astype(np.uint16), np.asarray(bfo).astype(np.uint16)


def segment_fl(g: np.ndarray, cfg: dict) -> np.ndarray:
    """FL만 넣은 Cellpose → 형광만 분할(보충) 물체가 붙은 세포 여럿을 한 물체로 그렸을 때 나누는 데 쓴다."""
    s = cfg["segment"]
    out, _, _ = model().eval(g, channel_axis=None, cellprob_threshold=s["cellprob"], flow_threshold=s["flow"], normalize=True)
    return np.asarray(out).astype(np.uint16)


def segment_bf(b: np.ndarray, cfg: dict) -> np.ndarray:
    """BF만 넣은 Cellpose(조명 얼룩 뺀 BF) — 핵 모드의 세포 테두리(nuclei.process)."""
    s = cfg["segment"]
    out, _, _ = model().eval(flatten_bf(b, s["bf_flatten_sigma"], s["scale"]), channel_axis=None,
                             cellprob_threshold=s["cellprob"], flow_threshold=s["flow"], normalize=True)
    return np.asarray(out).astype(np.uint16)


MASK_NAMES = {"bffl": ["{tag}_bffl.png", "{tag}_bffl_cp+0.0.png"], "bf": ["{tag}_bf.png", "{tag}_bf_cp+0.0.png"], "fl": ["{tag}_fl.png"]}


def load_masks(folder: Path, tag: str, shape, kinds=("bffl", "bf")) -> tuple | None:
    """미리 만든 마스크를 kinds 순서로 읽는다. 하나라도 없으면 None."""
    out = []
    for kind in kinds:
        m = None
        for pat in MASK_NAMES[kind]:
            p = Path(folder) / pat.format(tag=tag)
            if p.exists():
                m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                break
        if m is None:
            return None
        if m.shape != tuple(shape):
            m = cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        out.append(m.astype(np.int32))
    return tuple(out)


def save_masks(folder: Path, tag: str, bffl: np.ndarray, bf: np.ndarray, fl: np.ndarray | None = None):
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"{tag}_bffl.png"), bffl.astype(np.uint16))
    cv2.imwrite(str(folder / f"{tag}_bf.png"), bf.astype(np.uint16))
    if fl is not None:
        cv2.imwrite(str(folder / f"{tag}_fl.png"), fl.astype(np.uint16))
