# cellcount

같은 자리에서 찍은 BF(위상차) · Hoechst · PI · 칼세인 사진 네 장으로, 칩 구덩이의 네모 벽 **안쪽 세포만** 골라 산 세포 · 죽은 세포를 세고 생존율을 냅니다. 결과는 세포 테두리를 확대해 확인하는 검토 페이지(`review.html`)와 CSV로 나옵니다.

## 실행 방법

Python 3.12가 필요합니다. [uv](https://docs.astral.sh/uv/getting-started/installation/)를 먼저 설치하면 Python까지 알아서 받습니다. 맥은 macOS 14 이상이어야 합니다.

1. 이 저장소 첫 화면의 초록색 **Code ▸ Download ZIP**으로 받아 압축을 풀고(또는 `git clone`), 그 폴더에서 터미널(윈도우는 PowerShell)을 엽니다.
2. 설치합니다.
   ```bash
   uv venv --python 3.12
   uv pip install -r requirements.txt
   ```
3. 예시 사진 세 자리를 셉니다. 저장된 분할을 쓰므로 GPU와 모델이 필요 없습니다.
   ```bash
   uv run python -m cellcount run live-dead --masks examples/masks
   ```
   저장된 분할(`examples/masks`)은 Cellpose-SAM이 이 사진들의 BF에서 그린 세포 테두리입니다. 이것을 쓰면 그 한 단계만 건너뛰고, 정렬 · 핵 찾기 · 구덩이 네모 찾기 · 산/죽음 판정은 사진에서 그때 계산합니다.
4. 끝에 나온 `output/live-dead/<날짜>_세포계수/review.html`을 더블클릭해 브라우저로 열고 테두리와 판정을 봅니다.
5. 개수가 아래 '시험해 보기'와 같은지 확인합니다.
   ```bash
   uv run python tests/test_examples.py
   ```
6. (선택) 세포 테두리까지 처음부터 계산합니다. Cellpose-SAM이 BF 사진에서 세포를 새로 나눕니다.
   ```bash
   uv pip install -r requirements-full.txt
   uv run python -m cellcount run live-dead
   ```
   첫 실행 때 모델(약 1.2 GB)을 내려받습니다. Apple 칩 맥북 프로(GPU)에서는 세 자리에 52초 걸렸고, 새로 그린 테두리가 `examples/masks`와 픽셀까지 같아 개수도 같았습니다. GPU가 없으면 훨씬 오래 걸립니다. 중간에 `UserWarning: Sparse invariant checks …`가 나와도 정상입니다.

uv 없이 하려면 `python -m venv .venv`로 환경을 만들어 켠 뒤 `pip install -r requirements.txt`를 하고, 위 명령에서 `uv run`을 빼고 실행합니다.

## 앱으로 실행

명령 대신 창에서 사진 폴더를 고르고, 세고, 검토할 수 있습니다. 위 '실행 방법' 2번(설치)까지 한 뒤 엽니다.

```bash
uv run python -m cellcount app
```

1. **사진 넣기**: [폴더 선택…]을 누르면 예시 사진 폴더(`examples/live-dead`)에서 선택 창이 열립니다. 그대로 그 폴더를 고르거나, 위 목록에서 `live-dead`를 고릅니다.
2. **짝 확인**: 자리마다 BF · Hoechst · PI · 칼세인 네 장이 묶였는지 봅니다.
3. **계수**: [▶ 계수 실행]을 누릅니다. 예시 사진은 저장된 분할(`examples/masks`)로 세므로 GPU와 모델이 필요 없고, 개수와 생존율이 아래 '시험해 보기'와 같습니다(36.8 · 66.0 · 73.0 %). 다른 폴더의 사진은 Cellpose-SAM으로 새로 분할하므로 `requirements-full.txt`가 필요합니다.
4. **결과 · 검토**: 사진 카드나 [검토 · 메모]를 누르면 앱 안에서 검토 화면이 열립니다. 사진마다 적은 메모는 결과 폴더의 `검토메모.json`에 저장됩니다.

결과는 명령줄 `run`과 같은 `output/` 폴더에 쌓이고, 앱 왼쪽 '이전 결과'에서 다시 열 수 있습니다. 앱 서버는 이 컴퓨터(`127.0.0.1`)에서만 열리고, 터미널에 주소(`http://127.0.0.1:<포트>/`)가 찍힙니다. 창이 뜨지 않으면 같은 화면을 기본 브라우저로 엽니다(끄려면 터미널에서 Ctrl+C).

```bash
uv run python -m cellcount app --browser
```

macOS에서 확인했습니다. 브라우저로 열었을 때 [사진 선택…] · [폴더 선택…] 창은 macOS에서만 열리니, 다른 운영체제에서는 위 목록에서 사진 폴더를 고릅니다.

## 필요한 것

- 패키지: `requirements.txt` 참고 (numpy · scipy · OpenCV · Pillow · scikit-image · 앱 창용 pywebview)
- 사진을 새로 분할할 때만: `requirements-full.txt` (Cellpose-SAM · PyTorch). 첫 실행 때 모델 약 1.2 GB를 내려받고, GPU를 권장합니다.
- API 키: 필요 없습니다.

## 시험해 보기

| 입력 (`examples/`) | 기대 결과 (구덩이 네모 안) |
|---|---|
| `live-dead/set1` + `masks/IMG-0004_bf.png` | 산 43 · 죽음 74(그중 겹침 14) · 애매 9 · 칼세인만 1, 생존율 36.8 % |
| `live-dead/set2` + `masks/IMG-0008_bf.png` | 산 68 · 죽음 35(그중 겹침 8) · 애매 3 · 칼세인만 0, 생존율 66.0 % |
| `live-dead/set3` + `masks/IMG-0012_bf.png` | 산 103 · 죽음 38(그중 겹침 17) · 애매 7 · 칼세인만 2, 생존율 73.0 % |

`tests/test_examples.py`가 이 개수를 확인합니다. 같은 사진과 같은 분할이면 어느 컴퓨터에서든 같아야 합니다. 사람이 센 정답과 맞춘 값은 아닙니다.

## 어떻게 세나요

1. **묶기**: 같은 폴더에서 BF 바로 뒤에 찍은 형광 세 장을 한 자리로 묶습니다. 사진 종류는 색으로 알아봅니다.
2. **맞추기**: PI와 칼세인을 Hoechst에 맞추고, BF를 형광 좌표로 옮깁니다.
3. **나누기**: BF는 Cellpose-SAM으로 세포를 나누고(또는 저장된 분할을 읽고), 핵은 Hoechst와 PI에서 찾습니다.
4. **구획 찾기**: BF에서 구덩이의 네모 벽을 찾아, 벽 띠 안쪽(주황 선)만 셉니다.
5. **판정**: 핵에 PI가 있으면 죽음, PI가 없고 칼세인이 밝으면 산, 둘 다 없으면 애매입니다. 핵이 없는 칼세인 물체는 '칼세인만'으로 따로 셉니다. 생존율은 산 ÷ (산 + 죽음)입니다.
6. **검토**: `review.html`에서 Hoechst · PI · 칼세인 · 합성 네 칸을 같이 확대해 봅니다. 정렬이 의심되거나 벽이 흐릿한 자리에는 경고가 붙습니다.

## 결과

`output/<사진 폴더>/<날짜>_세포계수/`에 저장됩니다. 같은 날 다시 돌리면 `_2`, `_3` 폴더가 새로 생깁니다.

| 파일 | 내용 |
|---|---|
| `review.html` | 브라우저 검토 페이지 |
| `요약.csv` | 자리별 산 · 죽음 · 애매 · 칼세인만 · 겹침 · 생존율 · 경고 |
| `세포목록.csv` | 세포(핵)별 위치와 판정 |
| `img/` | 테두리 그림 |
| `masks/` | BF 분할 결과(다음에 `--masks`로 다시 쓸 수 있음) |
| `설정.json` | 이번 실행에 쓴 값 |

테두리 색: 초록 = 산, 노랑 = 죽음, 자홍 = 겹침, 흰색 = 애매, 연보라 = 칼세인만, 하늘 = BF 세포, 회색 = 네모 밖(세지 않음), 주황 선 = 세는 네모.

## 내 사진으로 세기

`examples/` 아래에 새 폴더를 만들어 사진을 넣습니다. 규칙은 [examples/README.md](examples/README.md)에 있습니다. 새로 분할하려면 `requirements-full.txt`를 설치하고 `--masks` 없이 돌립니다.

```bash
uv run python -m cellcount pairs 내폴더
uv run python -m cellcount run 내폴더
```

`pairs`는 사진이 자리별로 맞게 묶였는지만 보여 줍니다.

## 한계

- 3색 판정은 아직 사람이 센 결과와 맞춰 보지 않은 임시 방식입니다. 특히 겹침(PI가 있는데 칼세인도 밝음)과 애매는 `review.html`에서 직접 확인해야 합니다.
- 예시 세 자리는 한 칩에서 찍은 사진입니다. 다른 칩이나 다른 날 사진에서의 정확도는 따로 확인해야 합니다.
- PI 사진이 어두우면 Hoechst와의 어긋남을 재지 못해 기본 이동값을 씁니다(예시 set2 · set3).
- 설정값은 이 현미경의 5472 × 3648 px 사진과 이 칩의 구덩이 크기에 맞춘 값입니다. 배율, 세포, 칩이 다르면 `config.toml`을 고쳐야 합니다.
- 새로 분할하면 장치(GPU 종류, CPU)에 따라 결과가 조금 달라질 수 있습니다. 저장된 분할로 세면 개수가 같습니다.

## 수업 키워드

- Dispersion: 현미경에서 따로 찍혀 흩어진 사진 네 장(BF · Hoechst · PI · 칼세인)을 자리별로 자동으로 묶어 한 흐름으로 처리합니다. GPU가 필요한 분할은 한 번만 해 두면, 다른 컴퓨터의 CPU에서도 같은 개수가 나옵니다.
- Democratization: 딥러닝 분할(Cellpose-SAM)을 모델 지식 없이 명령 한 줄로 쓰고, 세는 규칙을 내 칩과 내가 정한 구획(구덩이 네모 안)에 맞췄습니다.
- Automation: 묶기부터 정렬, 분할, 구획 찾기, 산/죽음 판정, 검토 페이지와 CSV까지 한 번에 해서, 사진을 보며 손으로 세던 일을 대신합니다.

## AI 사용 공개

- 코드 작성과 디버깅에 Anthropic의 Claude를 사용했습니다.
- AI가 만든 코드와 숫자는 예시 세 자리를 직접 돌려 `tests/test_examples.py`의 기대 개수와 같은지, 검토 화면에서 테두리와 판정을 눈으로 확인했습니다.

---

작성자: 2025021545 오수민
