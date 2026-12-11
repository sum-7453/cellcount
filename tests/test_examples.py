"""예시 검사(몇 초): examples/live-dead의 세 자리를 저장된 BF 분할(examples/masks)로 세어, 만든 사람의 컴퓨터에서 나온 개수와 같은지 본다.
같은 사진 · 같은 분할이면 어느 컴퓨터에서든 개수가 같아야 한다. 사람이 센 정답과 맞춘 것은 아니다.
실행(이 폴더에서): python tests/test_examples.py
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cellcount.__main__ import process_pair  # noqa: E402
from cellcount.config import load_config  # noqa: E402
from cellcount.pairs import make_pairs, scan  # noqa: E402

MASKS = ROOT / "examples/masks"
# 자리(Hoechst 사진 번호) → 구덩이 네모 안: 산 · 죽음 · 애매 · 칼세인만 · 겹침(죽음 중 칼세인도 밝음) · 생존율 %(산 ÷ (산 + 죽음))
EXPECTED = {
    "IMG-0004": dict(live=43, dead=74, amb=9, caonly=1, both=14, viab=36.8),
    "IMG-0008": dict(live=68, dead=35, amb=3, caonly=0, both=8, viab=66.0),
    "IMG-0012": dict(live=103, dead=38, amb=7, caonly=2, both=17, viab=73.0),
}
NAMES = dict(live="산", dead="죽음", amb="애매", caonly="칼세인만", both="겹침", viab="생존율 %")


def test_examples():
    cfg = load_config()
    pairs, unpaired = make_pairs(scan(ROOT / "examples/live-dead"), cfg["pairing"]["max_gap_s"])
    assert sorted(p["fl"]["tag"] for p in pairs) == sorted(EXPECTED) and not unpaired, "사진 묶음이 세 자리가 아닙니다"
    assert all("ca" in p for p in pairs), "칼세인 사진이 빠진 자리가 있습니다"
    with tempfile.TemporaryDirectory() as d:
        for p in sorted(pairs, key=lambda p: p["fl"]["num"]):
            tag = p["fl"]["tag"]
            assert (MASKS / f"{tag}_bf.png").exists(), f"저장된 분할이 없습니다: {tag}_bf.png"
            k = process_pair(p, cfg, Path(d), MASKS)["counts"]
            got = {x: k[x] for x in EXPECTED[tag]}
            print(f"{p['fl']['folder'].name} {tag}: " + " · ".join(f"{NAMES[x]} {v}" for x, v in got.items()))
            assert got == EXPECTED[tag], f"{tag}: {got} ≠ 기대 {EXPECTED[tag]}"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_examples()
    print("예시 세 자리 개수 모두 같음")
