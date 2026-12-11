"""cellcount 앱 — 창(pywebview) 안의 웹 화면에서 사진 폴더를 고르고 계수를 돌리고 검토한다.
  python -m cellcount app            창으로 열기
  python -m cellcount app --browser  pywebview가 안 될 때: 같은 화면을 기본 브라우저로(사진 · 폴더 선택 창은 macOS만)
서버는 127.0.0.1(이 컴퓨터)에서만, 앱 화면에서 온 요청만 받는다. 계산은 CLI run과 같은 엔진(count) · 같은 output/.
선택 창은 예시 사진 폴더(examples/live-dead)에서 열리고, 예시 사진은 저장된 분할(examples/masks)로 센다(run live-dead --masks examples/masks와 같음).
검토는 앱 안 /review — 메모는 결과 폴더의 검토메모.json.
보정([보정] 버튼: '이 테두리 = N개' · '여기 세포 하나 더')은 결과 폴더의 보정.json, 요약.csv 끝의 '보정셈' · '보정' 두 칸.
핵 모드(Hoechst · PI, 칼세인까지 찍었으면 3색) 결과도 목록 · 결과 카드 · 검토 메모까지 같은 화면(보정은 아직 칼세인만).
"""
import csv
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import webbrowser
from collections import Counter
from datetime import datetime
from html import escape as html_escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

import cv2

from . import METHOD, __version__
from .config import APP_ROOT, experiments_dir, load_config, nfc, run_dir
from .pairs import label_of, make_pairs, rows_for, scan, selection_base

UI = Path(__file__).parent / "ui"
SAMPLE = APP_ROOT / "examples" / "live-dead"  # 기본 사진 폴더(예시) — 선택 창이 여기서 열린다
MASKS = APP_ROOT / "examples" / "masks"  # 예시 사진의 저장된 BF 분할(GPU · 모델 없이 셈)
CONFIG = None   # 설정 파일(None = 앱 폴더의 config.toml) — 쓸 때마다 새로 읽는다
WINDOW = None   # pywebview 창(브라우저 모드면 None)
SEL = {}        # 지금 고른 사진: base · pairs
JOB = dict(state="idle", done=0, n=0, now="", log=[], out=None, failed=[])
STOP = threading.Event()
THREAD = None
RUN_LOCK = threading.Lock()  # 실행을 두 번 눌러도 작업은 하나
MEMO_LOCK = threading.Lock()  # 메모 파일 읽기-고치기-쓰기를 한 번에 하나씩
FIX_LOCK = threading.Lock()  # 보정.json · 요약.csv 보정 칸도
TAG = re.compile(r"IMG-\d+")  # fullmatch로만 쓴다


def cfg() -> dict:
    return load_config(CONFIG)


def out_root() -> Path:
    r = Path(cfg()["paths"]["output_root"])
    return r if r.is_absolute() else APP_ROOT / r


def inside_output(p) -> Path:
    """결과 폴더(output/) 안의 경로만 받는다. 상대 경로는 앱 폴더 기준(화면은 show_path로 상대 경로를 쓴다)."""
    p = Path(p)
    p, root = (p if p.is_absolute() else APP_ROOT / p).resolve(), out_root().resolve()
    if p != root and root not in p.parents:
        raise ValueError("결과 폴더(output/) 밖입니다.")
    return p


def result_dir(p) -> Path:
    """결과 폴더(output/ 안이고 cells/가 있는 곳)만 받는다."""
    d = inside_output(p)
    if not (d / "cells").is_dir():
        raise ValueError("결과 폴더가 아닙니다(cells/ 없음).")
    return d


def show_path(p) -> str:
    """앱 폴더 안이면 앱 폴더 기준 경로(화면에 사용자 이름이 든 전체 경로가 안 나오게), 아니면 전체 경로."""
    try:
        return Path(p).resolve().relative_to(APP_ROOT).as_posix()
    except ValueError:
        return str(p)


def read_memos(d: Path, strict: bool = False) -> dict:
    """결과 폴더의 검토메모.json → {사진: {text, …}}. 파일이 없으면 빈 것.
    있는데 못 읽으면(손으로 고치다 깨짐 등) strict일 때 멈춘다 — 빈 것으로 보고 덮어써 메모를 잃지 않게."""
    p = d / "검토메모.json"
    if not p.exists():
        return {}
    try:
        m = json.loads(p.read_text(encoding="utf-8")).get("memos", {})
        return {str(t): v if isinstance(v, dict) else {"text": str(v)} for t, v in m.items()}
    except (OSError, ValueError, AttributeError) as e:
        if strict:
            raise ValueError(f"결과 폴더의 검토메모.json을 읽을 수 없어 멈췄습니다(파일은 그대로 둠): {e}")
        return {}


def summary_head(d: Path) -> str:
    try:
        with open(d / "요약.csv", encoding="utf-8-sig") as fh:
            return fh.readline()
    except OSError:
        return ""


def is_nuclei(d: Path) -> bool:
    """핵 모드(Hoechst · PI) 결과인가 — 요약.csv 첫 줄로 본다(share와 같은 기준)."""
    return "사진(Hoechst)" in summary_head(d)


def summary_rows(d: Path) -> list[dict]:
    """결과 폴더의 요약.csv → 사진별 개수 · QC 경고(0.1.0 결과에는 QC 칸이 없다) · 보정셈(보정한 결과만).
    핵 모드 결과는 산 · 죽음 · 생존율 · 핵 안 보임 · BF가 놓친 핵(보정 없음). 3색이면 생존율은 3색 기준이고 애매 · 겹침 · 칼세인만 ·
    Hoechst · PI 생존율이 더 있다(두 색 결과와, 3색 결과 안의 칼세인 없는 자리는 None)."""
    if not (d / "요약.csv").exists():
        return []
    with open(d / "요약.csv", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if rows and "사진(Hoechst)" in rows[0]:
        return [dict(mode="nuclei", tag=r["사진(Hoechst)"], label=r["자리"], exposure=r["Hoechst노출_s"], pi_exposure=r["PI노출_s"],
                     ca_exposure=r.get("칼세인노출_s") or None,
                     sat=r["포화_%"], live=int(r["산세포"]), dead=int(r["죽은세포"]), viab=r["생존율_%" if "생존율_%" in r else "생존율_3색_%"],
                     **{k: int(r[c]) if r.get(c) else None for k, c in (("amb", "애매"), ("both", "겹침"), ("caonly", "칼세인만"))},
                     viab_ho=r.get("생존율_Hoechst·PI_%"), nonuc=int(r["핵안보임_BF만"]),
                     nuc_only=int(r["BF가놓친핵"]), outside=int(r["네모밖"]) if r.get("네모밖") else None,  # 네모 기능(11-26) 전 결과는 None
                     qc=r.get("QC경고") or "", fixed=None) for r in rows]
    return [dict(mode="calcein", tag=r["사진(FL)"], label=r["자리"], exposure=r["FL노출_s"], sat=r["포화_%"], bright=int(r["칼세인밝음_셈"]),
                 weak=int(r["칼세인약함"]), neg=int(r["BF에만"]), edge=int(r["홈가장자리띠"]), qc=r.get("QC경고") or "",
                 fixed=int(r["보정셈"]) if (r.get("보정셈") or "").strip() else None)
            for r in rows]


def read_fixes(d: Path, strict: bool = False) -> dict:
    """결과 폴더의 보정.json → {사진: [보정, …]} (보정 = {id, n} 또는 {add: [x, y]}). 없으면 빈 것.
    있는데 못 읽으면 strict일 때 멈춘다 — 빈 것으로 보고 덮어써 보정을 잃지 않게(메모와 같음)."""
    p = d / "보정.json"
    if not p.exists():
        return {}
    try:
        f = json.loads(p.read_text(encoding="utf-8")).get("fixes", {})
        return {str(t): [x for x in v if isinstance(x, dict)] for t, v in f.items() if isinstance(v, list)}
    except (OSError, ValueError, AttributeError) as e:
        if strict:
            raise ValueError(f"결과 폴더의 보정.json을 읽을 수 없어 멈췄습니다(파일은 그대로 둠): {e}")
        return {}


def fix_view(info: dict, items: list) -> tuple[list, int, str]:
    """사진 하나의 보정 → (화면용 목록, 보정셈, 요약.csv '보정' 칸 글).
    보정셈 = 칼세인밝음_셈 + Σ(N − 1)(셈에 드는 세포 = 밝음 · 가장자리 띠 밖) + 세포 하나 더 수. 약함 · 가장자리 · BF에만 보정은 기록만."""
    cells = {c["id"]: c for c in info["cells"]}
    total, out, words = info["counts"]["bright"], [], []
    for f in items:
        if "add" in f:
            x, y = f["add"]
            total += 1
            out.append(dict(kind="add", x=x, y=y))
            words.append(f"+1({x:.0f}, {y:.0f})")
            continue
        c = cells.get(f.get("id"))
        if c is None:  # 손으로 고친 파일 등
            out.append(dict(kind="missing", id=f.get("id"), n=f.get("n")))
            words.append(f"{f.get('id')}번=?(없는 번호)")
            continue
        counted = c["cls"] == "bright" and not c["edge"]
        if counted:
            total += int(f["n"]) - 1
        out.append(dict(kind="set", id=c["id"], n=int(f["n"]), x=c["cx_full"], y=c["cy_full"], cls=c["cls"], edge=c["edge"], counted=counted))
        words.append(f"{c['id']}번={f['n']}" + ("" if counted else "(셈 밖)"))
    return out, total, " · ".join(words)


# ---- 화면이 부르는 명령: GET은 q(질의 문자열), POST는 body(JSON) ----

def api_info(q):
    return dict(version=__version__, method=METHOD, window=WINDOW is not None)


def api_runs(q):
    runs = []
    for d in sorted(experiments_dir(cfg()).iterdir(), key=lambda x: nfc(x.name)):
        if d.is_dir() and not d.name.startswith("."):
            n = sum(1 for p in d.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg") and "IMG-" in p.name)
            if n:
                runs.append(dict(name=nfc(d.name), photos=n))
    return dict(runs=runs)


def api_pick(body):
    """기본 선택 창 → 고른 경로들(취소하면 빈 목록). 창은 예시 사진 폴더(examples/live-dead)에서 열린다."""
    folder = body.get("kind") == "folder"
    start = str(SAMPLE if SAMPLE.is_dir() else experiments_dir(cfg()).resolve())
    if WINDOW is not None:
        import webview
        if folder:
            r = WINDOW.create_file_dialog(webview.FileDialog.FOLDER, directory=start)
        else:
            r = WINDOW.create_file_dialog(webview.FileDialog.OPEN, directory=start, allow_multiple=True,
                                          file_types=("사진 (*.jpg;*.jpeg)",))
        return dict(paths=[str(x) for x in (r or [])])
    if sys.platform != "darwin":
        raise ValueError("브라우저 모드의 선택 창은 macOS에서만 열립니다 — 목록에서 사진 폴더를 고르거나 창 모드(app)로 여세요.")
    loc = 'default location (POSIX file "%s")' % start.replace("\\", "\\\\").replace('"', '\\"')
    if folder:  # 브라우저 모드: osascript로 같은 맥 선택 창
        script = f'POSIX path of (choose folder with prompt "사진 폴더 선택" {loc})'
    else:
        script = ('set fs to choose file of type {"public.jpeg"} with prompt "사진 선택 — 형광(FL 또는 PI · Hoechst)과 같은 자리 BF를 함께" '
                  f'{loc} with multiple selections allowed\nset out to ""\nrepeat with f in fs\n'
                  'set out to out & POSIX path of f & linefeed\nend repeat\nreturn out')
    p = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    return dict(paths=[x for x in p.stdout.splitlines() if x.strip()])


def api_select(body):
    """런 이름 · 고른 사진 · 고른 폴더 → 짝 목록. 이 선택을 실행할 대상으로 기억한다."""
    if JOB["state"] == "running":
        raise ValueError("계수 중에는 사진을 바꿀 수 없습니다.")
    c = cfg()
    exp = experiments_dir(c).resolve()  # 설정의 상대 경로(examples)를 선택 창의 전체 경로와 견주게
    if body.get("run"):
        base = run_dir(c, body["run"])
        rows = scan(base)
    elif body.get("folder"):
        folder = Path(body["folder"])
        base = selection_base([folder / "_"], exp)
        rows = rows_for(folder.rglob("*"), base)
    else:
        paths = [Path(p) for p in body.get("paths") or []]
        if not paths:
            raise ValueError("고른 사진이 없습니다.")
        base = selection_base(paths, exp)
        rows = rows_for(paths, base)
    pairs, unpaired = make_pairs(rows, c["pairing"]["max_gap_s"])
    SEL.update(base=base, pairs=pairs)

    def gap(p):
        f, b = p["fl"], p["bf"]
        return round((f["time"] - b["time"]).total_seconds()) if f["time"] and b["time"] else None

    n = Counter(r["kind"] for r in rows)
    return dict(name=nfc(base.name), photos=len(rows), bf=n["BF"], fl=n["FL"], pi=n["PI"], ho=n["HO"], out=nfc(show_path(out_root() / nfc(base.name))),
                pairs=[dict(fl=p["fl"]["tag"], pi=p["pi"]["tag"] if "pi" in p else None, ca=p["ca"]["tag"] if "ca" in p else None,
                            bf=p["bf"]["tag"], label=label_of(p["fl"]),
                            exposure=p["fl"]["exposure"], gap=gap(p)) for p in pairs],  # 핵 모드: fl = Hoechst
                unpaired=[dict(fl=u["tag"], kind=u["kind"], label=label_of(u), exposure=u["exposure"]) for u in unpaired])


def api_start(body):
    global THREAD
    c = cfg()  # 설정을 못 읽으면 '계수 중'으로 바꾸기 전에 알린다
    with RUN_LOCK:
        if JOB["state"] == "running":
            raise ValueError("이미 계수 중입니다.")
        if not SEL.get("pairs"):
            raise ValueError("계수할 짝이 없습니다 — 형광(FL)과 같은 자리 BF를 함께 골라 주세요.")
        STOP.clear()
        JOB.update(state="running", done=0, n=len(SEL["pairs"]), now="", log=[], out=None, failed=[], closing=False)
        THREAD = threading.Thread(target=job, args=(c, SEL["base"], list(SEL["pairs"])), daemon=True)
        THREAD.start()
    return dict(ok=True)


def saved_masks(pairs):
    """예시 사진(examples/live-dead 안)만 세면 저장된 분할 폴더, 아니면 None(Cellpose로 새로 분할).
    다른 사진에는 번호가 같아도 예시 분할을 쓰지 않는다(크기가 달라도 늘려 읽어 엉뚱한 테두리가 됨)."""
    root = nfc(SAMPLE.resolve()) + os.sep
    if not MASKS.is_dir() or not all(nfc(Path(x["path"]).resolve()).startswith(root) for p in pairs for x in p.values()):
        return None
    return Path(os.path.relpath(MASKS)) if Path.cwd().resolve() == APP_ROOT else MASKS  # 검토 화면에 examples/masks로 보이게


def job(c, base, pairs):
    def log(s):
        s = s.replace(str(APP_ROOT) + os.sep, "")  # 화면 · 터미널에 전체 경로 대신 앱 폴더 기준 경로
        JOB["log"].append(s)
        print(s, flush=True)

    awake = None
    try:
        from .__main__ import count
        if shutil.which("caffeinate"):  # 계수하는 동안만 잠자기 방지(-w: 앱이 갑자기 꺼져도 함께 끝남)
            awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        masks = saved_masks(pairs)
        if masks:
            log(f"예시 사진 — 저장된 분할({masks.as_posix()})로 셉니다(Cellpose 없이).")
        results, out, failed = count(base, pairs, c, masks=masks, log=log, stop=STOP.is_set,
                                     progress=lambda i, n, tag: JOB.update(done=i - 1, now=tag))
        done = len(results) + len(failed)
        JOB.update(state="stopped" if done < len(pairs) else "done", done=done, now="", out=show_path(out),
                   failed=[f["tag"] for f in failed])
    except (Exception, SystemExit) as e:  # 엔진 밖 오류(설정 · 폴더 · Cellpose 없음 등)도 화면에 보인다
        log(f"오류: {type(e).__name__}: {e}")
        JOB.update(state="error", now="")
    finally:
        if awake:
            awake.terminate()


def api_stop(body):
    STOP.set()
    return dict(ok=True)


def api_status(q):
    return {**JOB, "log": JOB["log"][-300:], "stopping": STOP.is_set()}


def run_meta(d: Path) -> dict:
    """설정.json의 짝 수 · 중지 · 실패(0.1.x 결과에는 없다)."""
    try:
        m = json.loads((d / "설정.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return dict(pairs=None, stopped=False, failed=[])
    return dict(pairs=m.get("pairs"), stopped=bool(m.get("stopped")), failed=m.get("failed") or [])


def api_results(q):
    """결과 폴더(요약.csv가 있는 output/<사진 폴더>/<날짜>_세포계수*) — 명령줄 run으로 센 것도 함께, 최근 것부터."""
    items = []
    for s in out_root().glob("*/*/요약.csv"):
        try:
            rows = summary_rows(s.parent)
        except (OSError, KeyError, ValueError):
            continue  # 읽을 수 없는 요약은 목록에서 뺀다
        m = run_meta(s.parent)
        if rows and rows[0]["mode"] == "nuclei":
            three = [r for r in rows if r["amb"] is not None]  # 3색 결과면 칼세인까지 찍은 자리만 더한다(안 찍은 자리의 산에는 애매가 섞임)
            live, dead, amb = (sum(r[k] or 0 for r in three or rows) for k in ("live", "dead", "amb"))
            pc = lambda a: round(100 * a / (a + dead), 1) if a + dead else None  # noqa: E731
            got = dict(mode="nuclei", live=live, dead=dead, viab=pc(live), viab_ho=pc(live + amb) if three else None)
        else:
            fixed = sum(r["bright"] if r["fixed"] is None else r["fixed"] for r in rows) if any(r["fixed"] is not None for r in rows) else None
            got = dict(mode="calcein", bright=sum(r["bright"] for r in rows), fixed=fixed)
        items.append(dict(path=show_path(s.parent), run=nfc(s.parent.parent.name), name=nfc(s.parent.name), mtime=s.stat().st_mtime,
                          images=len(rows), qc=sum(1 for r in rows if r["qc"]), pairs=m["pairs"], stopped=m["stopped"],
                          failed=len(m["failed"]), memos=len(read_memos(s.parent)), **got))
    return dict(results=sorted(items, key=lambda x: -x["mtime"]))


def api_result(q):
    d = inside_output(q["path"][0])
    rel = d.relative_to(out_root().resolve()).as_posix()
    rows = summary_rows(d)
    for r in rows:
        r["thumb"] = quote(f"/output/{rel}/img/{r['tag']}_FL.jpg")  # 폴더 이름에 # · ? · %가 있어도 안 깨지게
    return dict(path=show_path(d), run=nfc(d.parent.name), name=nfc(d.name), mode=rows[0]["mode"] if rows else "calcein", rows=rows, **run_meta(d))


def api_memos(q):
    return dict(memos=read_memos(result_dir(q["path"][0]), strict=True))


def has_photo(d: Path, tag: str) -> bool:
    """이 결과의 사진 이름인가(IMG-번호 꼴 + cells/<사진>.json 있음) — 파일 이름에 쓰기 전에 꼭 확인."""
    return bool(TAG.fullmatch(tag)) and (d / "cells" / f"{tag}.json").exists()


def api_memo(body):
    """사진 하나의 메모 → 결과 폴더의 검토메모.json(빈 메모는 지운다). 쓰다가 끊겨도 파일이 깨지지 않게 임시 파일 → 바꿔치기."""
    d, tag, text = result_dir(body["path"]), str(body.get("tag", "")), str(body.get("text") or "")
    if not has_photo(d, tag):
        raise ValueError(f"이 결과에 없는 사진: {tag}")
    with MEMO_LOCK:
        memos = read_memos(d, strict=True)
        if text.strip():
            memos[tag] = dict(text=text, updated=datetime.now().isoformat(timespec="seconds"))
        else:
            memos.pop(tag, None)
        tmp = d / f"검토메모.json.{os.getpid()}.tmp"  # 앱 창이 둘이어도 임시 파일이 겹치지 않게
        tmp.write_text(json.dumps(dict(version=__version__, result=f"{nfc(d.parent.name)}/{nfc(d.name)}", memos=memos),
                                  ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, d / "검토메모.json")
    return dict(ok=True, n=len(memos))


def load_cells(d: Path, tag: str) -> dict:
    if not has_photo(d, tag):
        raise ValueError(f"이 결과에 없는 사진: {tag}")
    return json.loads((d / "cells" / f"{tag}.json").read_text(encoding="utf-8"))


def fixes_payload(d: Path, fixes: dict) -> dict:
    """화면용: 사진마다 보정 목록(세포 위치 · 셈에 드는지) · 보정셈. 핵 모드 결과는 보정이 없어 빈 것."""
    if is_nuclei(d):
        return dict(fixes={})
    out = {}
    for p in sorted((d / "cells").glob("*.json")):
        if has_photo(d, p.stem):
            items, total, _ = fix_view(load_cells(d, p.stem), fixes.get(p.stem, []))
            out[p.stem] = dict(items=items, corrected=total)
    return dict(fixes=out)


def api_fixes(q):
    d = result_dir(q["path"][0])
    return fixes_payload(d, read_fixes(d, strict=True))


def api_cell_at(q):
    """누른 자리(원본 px)의 세포 — 결과의 번호 지도(labels/, 화면의 테두리와 같은 것)에서. 테두리 밖이면 cell = None."""
    d, tag = result_dir(q["path"][0]), q["tag"][0]
    info = load_cells(d, tag)
    x, y = float(q["x"][0]), float(q["y"][0])
    H, W = info["full_shape"]
    if not (0 <= x < W and 0 <= y < H):
        raise ValueError(f"사진 밖 좌표: ({x:.0f}, {y:.0f})")
    lab = cv2.imread(str(d / "labels" / f"{tag}.png"), cv2.IMREAD_UNCHANGED)
    if lab is None:
        raise ValueError("이 결과에는 세포 번호 지도(labels/)가 없어 보정할 수 없습니다 — 다시 세면 생깁니다.")
    MS = info["scale"]
    i = int(lab[min(lab.shape[0] - 1, int(y * MS)), min(lab.shape[1] - 1, int(x * MS))])
    c = next((c for c in info["cells"] if c["id"] == i), None) if i else None
    return dict(cell=None if c is None else dict(id=c["id"], cls=c["cls"], src=c["src"], edge=c["edge"],
                                                 counted=c["cls"] == "bright" and not c["edge"]))


def write_summary_fixes(d: Path, fixes: dict):
    """요약.csv 맨 끝 '보정셈' · '보정' 두 칸만 다시 쓴다 — 기계가 센 칸 · 방법은 그대로. 요약.csv가 없으면 넘어간다."""
    p = d / "요약.csv"
    if not p.exists():
        return
    with open(p, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    head, body = rows[0], rows[1:]
    if "보정셈" in head:  # 전에 더한 두 칸(늘 맨 끝)은 다시 계산
        k = head.index("보정셈")
        head, body = head[:k], [r[:k] for r in body]
    i_tag, i_bright = head.index("사진(FL)"), head.index("칼세인밝음_셈")
    out = [head + ["보정셈", "보정"]]
    for r in body:
        if has_photo(d, r[i_tag]):
            _, total, text = fix_view(load_cells(d, r[i_tag]), fixes.get(r[i_tag], []))
        else:
            total, text = r[i_bright], ""
        out.append(r + [total, text])
    tmp = d / f"요약.csv.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:
        csv.writer(fh).writerows(out)
    os.replace(tmp, p)


def _int(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f"{what}는 {lo}–{hi} 정수여야 합니다: {v!r}")
    return v


def api_fix(body):
    """보정 하나: {id, n}(그 세포 = N개, n=None이면 지움) · {add: [x, y]}(세포 하나 더) · {unadd: [x, y]}(지움).
    결과 폴더의 보정.json(임시 파일 → 바꿔치기)과 요약.csv 두 칸을 함께 고친다."""
    d, tag = result_dir(body["path"]), str(body.get("tag", ""))
    if is_nuclei(d):
        raise ValueError("핵 모드(Hoechst · PI) 결과에는 아직 보정이 없습니다 — 틀린 곳은 메모로 적어 주세요.")
    info = load_cells(d, tag)
    H, W = info["full_shape"]
    if "add" in body or "unadd" in body:
        xy = body.get("add") if "add" in body else body.get("unadd")
        if not (isinstance(xy, list) and len(xy) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in xy)):
            raise ValueError(f"좌표는 [x, y] 숫자 두 개여야 합니다: {xy!r}")
        x, y = (int(round(v)) for v in xy)
        if not (0 <= x < W and 0 <= y < H):
            raise ValueError(f"사진 밖 좌표: ({x}, {y})")
        key, rec = ("add", [x, y]), (dict(add=[x, y]) if "add" in body else None)
    elif "id" in body:
        i, n = _int(body["id"], 1, 10 ** 6, "세포 번호"), body.get("n")
        if n is not None and not any(c["id"] == i for c in info["cells"]):  # 지우기는 손으로 고친 파일의 없는 번호도
            raise ValueError(f"이 사진에 없는 번호: {i}")
        key, rec = ("id", i), (None if n is None else dict(id=i, n=_int(n, 0, 99, "세포 수")))
    else:
        raise ValueError("보정 내용이 없습니다(id · n 또는 add).")
    with FIX_LOCK:
        fixes = read_fixes(d, strict=True)
        items = fixes.get(tag, [])
        k = next((j for j, f in enumerate(items) if f.get(key[0]) == key[1]), None)
        if rec is None:
            if k is not None:
                items.pop(k)
        else:
            rec["updated"] = datetime.now().isoformat(timespec="seconds")
            if k is None:
                items.append(rec)
            else:
                items[k] = rec  # 같은 세포에 다시 달면 마지막 값(목록 순서는 그대로)
        if items:
            fixes[tag] = items
        else:
            fixes.pop(tag, None)
        tmp = d / f"보정.json.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(dict(version=__version__, result=f"{nfc(d.parent.name)}/{nfc(d.name)}", fixes=fixes),
                                  ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, d / "보정.json")
        write_summary_fixes(d, fixes)
    return fixes_payload(d, fixes)


def review_page(q) -> str:
    """앱 안 검토 화면: 결과 폴더의 cells/*.json으로 지금 틀(viewer_template)을 그린다 → 예전 결과도 같은 화면, 메모는 결과 폴더에."""
    from .report import viewer_html

    d = result_dir(q["path"][0])
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((d / "cells").glob("*.json"))]
    try:
        meta = json.loads((d / "설정.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    name = nfc(meta.get("run_name") or d.parent.name)
    html = viewer_html(f"{name} 세포 계수 검토", results, meta.get("config") or cfg(),
                       app=dict(path=show_path(d), back="/?result=" + quote(show_path(d))), version=meta.get("version"), method=meta.get("method"))
    base = quote(f"/output/{d.relative_to(out_root().resolve()).as_posix()}/")
    return html.replace("<title>", f'<base href="{base}"><title>', 1)  # 그림(img/…)이 결과 폴더에서 열리게


def api_open(body):
    """결과 폴더를 Finder(윈도우는 탐색기)로 연다(검토는 앱 안 /review)."""
    d = inside_output(body["path"])
    if not d.is_dir():
        raise ValueError(f"없음: {d.name}")
    if sys.platform == "win32":
        os.startfile(d)
    else:
        subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(d)], check=False)
    return dict(ok=True)


GET = {"/api/info": api_info, "/api/runs": api_runs, "/api/status": api_status, "/api/results": api_results,
       "/api/result": api_result, "/api/memos": api_memos, "/api/fixes": api_fixes, "/api/cell_at": api_cell_at}
POST = {"/api/pick": api_pick, "/api/select": api_select, "/api/start": api_start, "/api/stop": api_stop,
        "/api/open": api_open, "/api/memo": api_memo, "/api/fix": api_fix}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # 조용히
        pass

    def send(self, code, body: bytes, ctype="text/plain; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def from_app(self) -> bool:
        """이 컴퓨터의 앱 화면에서 온 요청만(주소 바꿔치기 막기)."""
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def api(self, fn, arg):
        try:
            res, code = fn(arg), 200
        except PermissionError as e:
            res, code = dict(error=f"운영체제가 폴더 접근을 막았습니다({e.filename}). macOS라면 시스템 설정 › 개인정보 보호 및 보안 › "
                                   "파일 및 폴더에서 이 앱을 연 터미널의 폴더 접근을 켜 주세요."), 400
        except Exception as e:  # 이유를 화면에 그대로 보여 준다
            res, code = dict(error=str(e)), 400
        self.send(code, json.dumps(res, ensure_ascii=False, default=str).encode(), "application/json; charset=utf-8")

    def file(self, root: Path, rel: str):
        root = root.resolve()
        p = (root / rel).resolve()
        if root not in p.parents or not p.is_file():
            return self.send(404, b"not found")
        self.send(200, p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream")

    def do_GET(self):
        if not self.from_app():
            return self.send(403, b"forbidden")
        u = urlparse(self.path)
        if u.path in GET:
            return self.api(GET[u.path], parse_qs(u.query))
        if u.path == "/review":
            try:
                return self.send(200, review_page(parse_qs(u.query)).encode(), "text/html; charset=utf-8")
            except Exception as e:  # 앱 창에는 뒤로 가기 버튼이 없으니 돌아갈 길을 같이 준다
                msg = html_escape(f"검토 화면을 열 수 없습니다: {e}")
                return self.send(400, f'<meta charset="utf-8"><p>{msg}</p><p><a href="/">← 앱으로</a></p>'.encode(),
                                 "text/html; charset=utf-8")
        if u.path.startswith("/output/"):
            return self.file(out_root(), unquote(u.path[len("/output/"):]))
        return self.file(UI, unquote(u.path.lstrip("/")) or "index.html")

    def do_POST(self):
        # 다른 웹 페이지는 이 머리말을 붙여 보낼 수 없다(브라우저가 막음) → 몰래 보내는 명령 차단
        if not self.from_app() or self.headers.get("X-Cellcount") != "1":
            return self.send(403, b"forbidden")
        u = urlparse(self.path)
        if u.path not in POST:
            return self.send(404, b"not found")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except ValueError:
            return self.send(400, b"bad json")
        self.api(POST[u.path], body)


def serve(port=0, config=None):
    """서버만 띄운다(백그라운드 스레드). 반환: (서버, 주소)."""
    global CONFIG
    CONFIG = config
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/"


def on_closing():
    """창 닫기 · ⌘Q(둘 다 여기를 거친다): 계수 중이면 바로 닫지 않고 중지를 건 뒤, 지금 사진까지 저장하면 창을 닫는다.
    False를 돌려주면 pywebview가 닫기를 미룬다 — 그동안 화면에 '저장하고 닫는 중'이 보인다."""
    if THREAD is None or not THREAD.is_alive():
        return None
    if not JOB.get("closing"):
        STOP.set()
        JOB["closing"] = True

        def close_when_done():
            THREAD.join()
            WINDOW.destroy()

        threading.Thread(target=close_when_done, daemon=True).start()
    return False


def finish_job():
    """브라우저 모드에서 Ctrl+C로 끝낼 때: 계수 중이면 지금 사진까지 저장하고 끝낸다."""
    if THREAD is not None and THREAD.is_alive():
        print("계수 중 — 지금 사진까지 저장하고 끝냅니다…", flush=True)
        STOP.set()
        THREAD.join()


def main(browser=False, config=None):
    """앱 서버를 띄우고 창(pywebview)으로, browser면 기본 브라우저로 연다. 주소(포트)는 터미널에 찍는다."""
    global WINDOW
    srv, url = serve(config=config)
    if not browser:
        try:
            import webview
        except ImportError:
            print("pywebview가 없어 기본 브라우저로 엽니다(pip install -r requirements.txt로 설치됩니다).", flush=True)
            browser = True
    print(f"cellcount 앱: {url}  " + ("(끄려면 Ctrl+C)" if browser else "(창을 닫으면 끝납니다)"), flush=True)
    try:
        if browser:
            webbrowser.open(url)
            threading.Event().wait()
        else:
            WINDOW = webview.create_window(f"cellcount {__version__} — 세포 계수", url, width=1240, height=880,
                                           min_size=(900, 640), text_select=True)
            WINDOW.events.closing += on_closing
            icon = UI / "icon.png"  # 실행 중 Dock 아이콘(파이썬 기본 아이콘 대신)
            webview.start(icon=str(icon) if icon.exists() else None)
    except KeyboardInterrupt:
        pass
    finally:
        finish_job()
        srv.shutdown()
