# examples

평가자가 바로 돌려 볼 입력입니다. 실행 방법은 맨 위 폴더의 [README.md](../README.md)에 있습니다.

| 폴더 | 내용 |
|---|---|
| `live-dead/set1` · `set2` · `set3` | 실제 live/dead 염색 사진. 한 폴더가 한 자리이고, 같은 자리에서 연달아 찍은 네 장(BF → PI → 칼세인 → Hoechst, 번호도 이 순서)이 들어 있습니다. 카메라 정보는 지웠고 번호는 새로 매겼습니다. |
| `masks/` | 위 사진의 BF를 Cellpose-SAM으로 미리 분할한 결과(`<Hoechst 사진 번호>_bf.png`). `--masks examples/masks`로 주면 GPU · 모델 없이 셉니다. |

내 사진을 셀 때는 `examples/` 아래에 새 폴더를 만들고, 자리마다 BF를 먼저, 그 뒤에 Hoechst · PI · 칼세인 세 장(순서 무관)을 넣습니다. 파일 이름에 `IMG-0001.jpg`처럼 번호가 있어야 하고, BF 바로 다음 번호들이 그 자리의 형광 사진이어야 합니다. 사진 종류는 색(회색 BF · 파랑 Hoechst · 빨강 PI · 초록 칼세인)으로 알아봅니다.
