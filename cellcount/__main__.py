"""cellcount 명령줄 (이 폴더에서 실행).

  python -m cellcount pairs <사진 폴더>
      같은 자리 사진 묶음 보기(BF + Hoechst · PI · 칼세인 네 장, 또는 BF + 칼세인 두 장)
  python -m cellcount run <사진 폴더> [--masks 폴더] [--only IMG-0004,IMG-0008]
      묶음마다 분할 · 판정 → output/<폴더>/<YYMMDD>_세포계수/ (그림 · csv · review.html)
  python -m cellcount app [--browser]
      앱 창(사진 폴더 고르기 · 계수 · 결과 · 검토). --browser = 같은 화면을 기본 브라우저로

<사진 폴더> = examples/ 안의 폴더 이름(예: live-dead) 또는 전체 경로.
--masks = 저장된 분할 폴더. 주면 Cellpose 없이 그 뒤 단계만 한다.
"""
import argparse
import json
import sys
import time
import traceback
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from . import METHOD, __version__
from .config import APP_ROOT, load_config, nfc, output_dir, resolve, run_dir
from .pairs import label_of, make_pairs, scan


def _abs(p) -> Path:
    p = Path(p).expanduser()
    return resolve(p if p.is_absolute() else APP_ROOT / p)


def cmd_pairs(cfg, args):
    run = run_dir(cfg, args.run)
    rows = scan(run)
    pairs, unpaired = make_pairs(rows, cfg["pairing"]["max_gap_s"])
    kinds = {k: sum(r["kind"] == k for r in rows) for k in ("BF", "FL", "PI", "HO")}
    kinds_s = " · ".join(f"{'Hoechst' if k == 'HO' else k} {v}" for k, v in kinds.items() if v or k in ("BF", "FL"))
    print(f"{nfc(run.name)}: 사진 {len(rows)}장({kinds_s}) · 짝 {len(pairs)} · 짝 없는 형광 {len(unpaired)}")
    for p in pairs:
        f, b = p["fl"], p["bf"]
        gap = (f["time"] - b["time"]).total_seconds() if f["time"] and b["time"] else None
        ca = f" + 칼세인 {p['ca']['tag']}" if "ca" in p else ""
        what = f"Hoechst {f['tag']} + PI {p['pi']['tag']}{ca} ← BF {b['tag']}" if "pi" in p else f"{f['tag']} ← {b['tag']}"
        print(f"  {what}   {label_of(f):<14}" + (f" 형광 {f['exposure']} s" if f['exposure'] else "") + (f" · BF {gap:.0f} s 뒤" if gap is not None else ""))
    for u in unpaired:
        print(f"  {u['tag']}   ({'Hoechst' if u['kind'] == 'HO' else u['kind']} · 같은 자리 짝 없음 — 건너뜀)  {label_of(u)}" + (f"  형광 {u['exposure']} s" if u['exposure'] else ""))
    return pairs


def process_pair(pair, cfg, out: Path, masks_dir=None) -> dict:
    """FL · BF 한 쌍 → 세포 목록 · 검토 그림. out/에 img · masks · labels를 남긴다. PI가 든 짝(핵 모드)은 nuclei.process로."""
    if "pi" in pair:
        from .nuclei import process
        return process(pair, cfg, out, masks_dir)
    from .combine import combine, counts, qc
    from .flseg import fl_labels
    from .imaging import at_scale, read, register, shift_bf
    from .report import render
    from .segment import load_masks, save_masks, segment, segment_fl

    f, b = pair["fl"], pair["bf"]
    fl, bf = read(f["path"]), read(b["path"])
    shift, corr = register(fl, bf)
    MS = cfg["segment"]["scale"]
    g = at_scale(fl[..., 1].astype(np.float32), MS)
    b_full = shift_bf(bf, shift)
    bs = at_scale(b_full, MS)
    masks = load_masks(Path(masks_dir), f["tag"], g.shape) if masks_dir else None
    if masks is None:
        M, B = segment(g, bs, cfg)
        M, B, msrc = M.astype(np.int32), B.astype(np.int32), "새로 분할(Cellpose)"
    else:
        (M, B), msrc = masks, f"저장된 마스크 재사용({masks_dir})"
    C = None
    if cfg["supplement"].get("split_cellpose_fl"):  # 보충 물체를 붙은 세포들로 나눌 Cellpose 형광만 마스크(없으면 이것만 새로)
        got = load_masks(Path(masks_dir), f["tag"], g.shape, ("fl",)) if masks_dir else None
        if got is None:
            C = segment_fl(g, cfg).astype(np.int32)
            msrc += " + 형광만 새로" if masks is not None else ""
        else:
            (C,) = got
    save_masks(out / "masks", f["tag"], M, B, C)
    L31 = cv2.resize(fl_labels(fl).astype(np.float32), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    lab, cells, band, segs = combine(g, bs, M, B, L31, cfg, C)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "labels" / f"{f['tag']}.png"), lab.astype(np.uint16))
    a, bb = render(fl, b_full, lab, cells, band, cfg["output"]["overlay_scale"])
    (out / "img").mkdir(parents=True, exist_ok=True)
    q = [cv2.IMWRITE_JPEG_QUALITY, int(cfg["output"].get("jpeg_quality", 82))]
    cv2.imwrite(str(out / "img" / f"{f['tag']}_FL.jpg"), a, q)
    cv2.imwrite(str(out / "img" / f"{f['tag']}_BF.jpg"), bb, q)
    r = dict(tag=f["tag"], bf_tag=b["tag"], label=label_of(f), fl_file=f["rel"], bf_file=b["rel"], exposure=f["exposure"],
             sat_pct=round(100 * float((fl[..., 1] >= 250).mean()), 2), shift=[round(shift[0], 1), round(shift[1], 1)],
             corr=list(corr), segs=segs, masks=msrc, full_shape=list(fl.shape[:2]), ms_shape=list(g.shape), scale=MS,
             cells=cells, counts=counts(cells), w=a.shape[1], h=a.shape[0])
    r["qc"] = qc(r, cfg)
    return r


def _new_dir(base: Path, overwrite=False) -> Path:
    """새 결과 폴더(있으면 _2, _3 …). 만들기와 확인을 한 번에 해서 앱 · CLI가 동시에 돌아도 같은 폴더를 쓰지 않는다."""
    if overwrite:
        base.mkdir(parents=True, exist_ok=True)
        return base
    base.parent.mkdir(parents=True, exist_ok=True)
    out, k = base, 2
    while True:
        try:
            out.mkdir()
            return out
        except FileExistsError:
            out = base.with_name(f"{base.name}_{k}")
            k += 1


def count(run: Path, pairs: list[dict], cfg: dict, masks=None, log=None, stop=None, progress=None):
    """짝마다 분할 · 판정 → output/<런>/<YYMMDD>_세포계수/.
    사진 하나가 실패해도 나머지는 계속한다. stop()이 참이면 다음 사진 전에 멈추고 여기까지 저장한다.
    progress(i, n, tag)는 사진마다 시작할 때 불린다. 반환: (results, 결과 폴더, failed = [{tag, file, error}]).
    설정.json에 요청한 짝 수 · 센 수 · 실패 이유 · 중지 여부를 남긴다 — 중간에 끊겨도(Ctrl+C · 오류) 센 데까지 저장."""
    from .report import write_cells_csv, write_summary_csv, write_viewer

    nuc = any("pi" in p for p in pairs)  # 핵 모드(Hoechst · PI · BF 세 장) 런 — 칼세인만 짝(FL + BF)이 섞여 있으면 그 짝은 뺀다(칸이 달라 한 표에 못 담음)
    three = any("ca" in p for p in pairs)  # 그중 칼세인까지 찍은 3색 런
    if nuc:
        from .nuclei import NUC_METHOD, NUC_METHOD3, write_cells_csv, write_summary_csv  # noqa: F811
        method = NUC_METHOD3 if three else NUC_METHOD
    else:
        method = METHOD
    log = log or (lambda s: print(s, flush=True))
    out = _new_dir(output_dir(cfg, run) / f"{date.today():%y%m%d}_세포계수")
    (out / "cells").mkdir(exist_ok=True)
    log(f"cellcount {__version__} · {method}\n런: {nfc(run.name)} · 짝 {len(pairs)} · 결과: {out}")
    results, failed, stopped = [], [], False
    try:
        for i, p in enumerate(pairs, 1):
            if stop and stop():
                stopped = True
                log(f"중지 — {i - 1} / {len(pairs)}장까지 저장합니다.")
                break
            if progress:
                progress(i, len(pairs), p["fl"]["tag"])
            if nuc and "pi" not in p:
                failed.append(dict(tag=p["fl"]["tag"], file=p["fl"]["rel"], error="Hoechst · PI 짝이 없는 칼세인 사진 — 핵 모드 런에서는 안 셈(따로 골라 세기)"))
                log(f"[{i}/{len(pairs)}] {p['fl']['tag']} 건너뜀: {failed[-1]['error']}")
                continue
            t0 = time.time()
            try:
                r = process_pair(p, cfg, out, masks)
            except Exception as e:  # 사진 하나 때문에 전체를 버리지 않는다
                traceback.print_exc()
                failed.append(dict(tag=p["fl"]["tag"], file=p["fl"]["rel"], error=f"{type(e).__name__}: {e}"))
                log(f"[{i}/{len(pairs)}] {p['fl']['tag']} 실패: {failed[-1]['error']}")
                continue
            results.append(r)
            c = r["counts"]
            if three and "ca_tag" not in r:
                r["qc"].append("칼세인 사진 없음 — Hoechst · PI만으로 판정(산에 애매가 섞임)")
            if nuc:
                mid = (f"생존율 3색 {c['viab']} %(Hoechst · PI {c['viab_ho']} %) · 애매 {c['amb']} · 겹침 {c['both']} · 칼세인만 {c['caonly']}"
                       if "ca_tag" in r else f"생존율 {c['viab']} %")
                log(f"[{i}/{len(pairs)}] {r['tag']} ({r['label']}) 산 {c['live']} · 죽음 {c['dead']} · {mid} · "
                    f"핵 안 보임 {c['nonuc']} · BF가 놓친 핵 {c['nuc_only']} · 네모 밖 {c['outside']} · PI 이동 {r['pi_shift'][0]:+.1f},{r['pi_shift'][1]:+.1f}"
                    f"{'' if r['pi_ok'] else '(기본값)'} · BF 이동 {r['shift'][0]:+d},{r['shift'][1]:+d} · {time.time() - t0:.0f} s")
            else:
                log(f"[{i}/{len(pairs)}] {r['tag']} ({r['label']}) 밝음 {c['bright']} · 약함 {c['weak']} · BF에만 {c['neg']} · 가장자리 {c['edge']}"
                    f" · BF 이동 {r['shift'][0]:+.0f},{r['shift'][1]:+.0f} · {time.time() - t0:.0f} s")
            if r["qc"]:
                log("      ⚠ " + " · ".join(r["qc"]))
            (out / "cells" / f"{r['tag']}.json").write_text(json.dumps(r, ensure_ascii=False, default=str), encoding="utf-8")
    finally:
        if results:
            write_cells_csv(out / "세포목록.csv", results)
            write_summary_csv(out / "요약.csv", results)
            write_viewer(out, f"{nfc(run.name)} 세포 계수 검토", results, cfg)
        (out / "설정.json").write_text(json.dumps(dict(version=__version__, method=method, run=str(run), run_name=nfc(run.name),
                                                        date=f"{date.today()}", masks=str(masks) if masks else None,
                                                        pairs=len(pairs), done=len(results), stopped=stopped, failed=failed,
                                                        config=cfg), ensure_ascii=False, indent=1), encoding="utf-8")
    if not results:
        log("끝. 계수된 사진이 없습니다.")
    else:
        log(f"끝. 브라우저로 여세요: {out / 'review.html'}")
    return results, out, failed


def cmd_run(cfg, args):
    run = run_dir(cfg, args.run)
    pairs, unpaired = make_pairs(scan(run), cfg["pairing"]["max_gap_s"])
    if args.only:
        want = {t.strip() for t in args.only.split(",") if t.strip()}
        miss = want - {p["fl"]["tag"] for p in pairs}
        if miss:
            print(f"짝(FL + 같은 자리 BF)이 없어 건너뜀: {', '.join(sorted(miss))}")
        pairs = [p for p in pairs if p["fl"]["tag"] in want]
    if not pairs:
        sys.exit("처리할 짝이 없습니다 (pairs 명령으로 확인해 주세요).")
    if unpaired and not args.only:
        print(f"짝 없는 형광 {len(unpaired)}장 건너뜀(같은 자리 짝 없음)", flush=True)
    results, out, failed = count(run, pairs, cfg, _abs(args.masks) if args.masks else None)
    if failed:
        print(f"실패한 사진 {len(failed)}장: " + ", ".join(f"{f['tag']}({f['error']})" for f in failed))
    return results, out


def cmd_app(cfg, args):
    from .app import main as app_main
    app_main(browser=args.browser, config=args.config)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # 윈도우에서 출력을 파일로 돌려도 한글 · 기호 때문에 멈추지 않게
    ap = argparse.ArgumentParser(prog="cellcount", description="BF + 형광 사진 세포 계수(Hoechst · PI · 칼세인 3색은 구덩이 네모 안만)")
    ap.add_argument("--config", default=None, help="설정 파일(기본: 이 폴더의 config.toml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pairs", help="같은 자리 사진 묶음 보기"); a.add_argument("run", help="사진 폴더")
    a = sub.add_parser("run", help="계수"); a.add_argument("run", help="사진 폴더")
    a.add_argument("--only", help="이 사진만(쉼표로 구분)"); a.add_argument("--masks", help="저장된 분할 폴더")
    a = sub.add_parser("app", help="앱 창(사진 폴더 고르기 · 계수 · 검토)")
    a.add_argument("--browser", action="store_true", help="같은 화면을 기본 브라우저로")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    try:
        {"pairs": cmd_pairs, "run": cmd_run, "app": cmd_app}[args.cmd](cfg, args)
    except FileNotFoundError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
