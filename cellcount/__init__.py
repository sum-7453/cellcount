"""cellcount — BF + 형광(칼세인) 짝 사진으로 붙어 있는 세포를 세는 도구."""
__version__ = "0.8.0"
METHOD = "v1.3 (2026-10-22): Cellpose-SAM [FL,BF] + FL 보충(Cellpose 형광만으로 붙은 세포 나눔 · 번짐 뺀 테두리) + BF 단독 참고 + 칼세인 판정 + 홈 가장자리 띠(벽 방향에서 어긋난 선 뺌)"

from . import compat  # noqa: E402,F401 (윈도우 한글 경로)
