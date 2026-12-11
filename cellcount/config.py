"""설정(config.toml) 읽기 · 사진 폴더 찾기."""
import os
import tomllib
import unicodedata as ud
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent


def nfc(s) -> str:
    return ud.normalize("NFC", str(s))


def load_config(path=None) -> dict:
    p = Path(path) if path else APP_ROOT / "config.toml"
    cfg = tomllib.loads(p.read_text(encoding="utf-8"))
    for k, v in cfg.get("paths", {}).items():
        if isinstance(v, str):
            cfg["paths"][k] = os.path.expanduser(v)
    return cfg


def resolve(path) -> Path:
    """경로를 한 단계씩 찾는다. 그대로 없으면 한글 정규화(NFC/NFD)를 무시하고 같은 이름을 찾는다
    (맥 파일 이름은 분해형(NFD)인 경우가 있어, 리눅스 · 다른 도구에서 그대로 치면 못 찾는다)."""
    p = Path(os.path.expanduser(str(path)))
    if p.exists():
        return p
    cur = Path(p.anchor) if p.is_absolute() else Path(".")
    for part in p.parts[1:] if p.is_absolute() else p.parts:
        nxt = cur / part
        if not nxt.exists() and cur.is_dir():
            m = [d for d in cur.iterdir() if nfc(d.name) == nfc(part)]
            nxt = m[0] if m else nxt
        cur = nxt
    return cur


def experiments_dir(cfg) -> Path:
    return resolve(Path(cfg["paths"]["school_root"]) / cfg["paths"]["experiments"])


def find_child(parent: Path, name: str) -> Path:
    """맥 파일 이름은 한글이 분해형(NFD)일 수 있어 정규화해서 비교한다."""
    target = nfc(name)
    for d in parent.iterdir():
        if nfc(d.name) == target:
            return d
    raise FileNotFoundError(f"{parent}/{name}")


def run_dir(cfg, name_or_path: str) -> Path:
    """사진 폴더: 전체 경로, 또는 examples/ 안의 폴더 이름(앞부분만 써도 하나로 정해지면 됨, 예: live-dead)."""
    p = resolve(name_or_path)
    if p.is_dir() and (p.is_absolute() or os.sep in str(name_or_path)):
        return p
    base = experiments_dir(cfg)
    exact = [d for d in base.iterdir() if d.is_dir() and nfc(d.name) == nfc(name_or_path)]
    if exact:
        return exact[0]
    cands = [d for d in base.iterdir() if d.is_dir() and nfc(d.name).startswith(nfc(name_or_path))]
    if len(cands) == 1:
        return cands[0]
    names = ", ".join(nfc(d.name) for d in cands) or "없음"
    raise FileNotFoundError(f"사진 폴더를 하나로 정할 수 없음: {name_or_path} (후보: {names})")


def output_dir(cfg, run: Path) -> Path:
    root = Path(cfg["paths"]["output_root"])
    if not root.is_absolute():
        root = APP_ROOT / root
    return root / nfc(run.name)
