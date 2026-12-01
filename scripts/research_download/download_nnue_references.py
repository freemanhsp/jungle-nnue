#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
斗兽棋 NNUE 参考资料下载器（固定版本，2026-12-01）
只在可以访问 GitHub / arXiv / Pikafish 官网的设备运行。
Python 3.9+、Git；可选 pdftotext（Poppler）。
不安装依赖、不编译、不启动训练、不下载大型训练集或模型。
默认单独保存，已有文件绝不覆盖；支持断点后重新执行（已验证的项目会跳过）。
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

MANIFEST = json.loads('{"snapshot_date":"2026-12-01","purpose":"Offline research reference supplement for jungle NNUE thesis. No training data or executables intentionally downloaded.","repositories":[{"path":"repos/fairy-stockfish-datagen","source":"https://github.com/fairy-stockfish/variant-nnue-tools.git","branch_or_ref":"tools","commit":"1809b9debe20a560b17ce819a9685ff131c8f488","commit_date":"2026-11-21T14:42:45+01:00","tree":"e573704b68d8fdd6cffcb635ed6adb9a64a5b41c","files":145,"git_submodules":[]},{"path":"repos/fairy-stockfish-trainer","source":"https://github.com/fairy-stockfish/variant-nnue-pytorch.git","branch_or_ref":"master","commit":"8f3167a5ecc7311b74a79ac7ea7af33ed339e32f","commit_date":"2026-11-26T22:58:02+01:00","tree":"47231eedb28019fff95247457eb568eecafbeccf","files":78,"git_submodules":[]},{"path":"repos/fairy-stockfish-trainer-wiki","source":"https://github.com/fairy-stockfish/variant-nnue-pytorch.wiki.git","branch_or_ref":"master","commit":"668804196697bb157ae3f066382e60a8c46f0215","commit_date":"2026-02-19T15:00:11+01:00","tree":"d67702c8433c4f39da15ba1d9d1ad797792ad461","files":9,"git_submodules":[]},{"path":"repos/rapfi","source":"https://github.com/dotb1ue/rapfi.git","branch_or_ref":"master","commit":"1387d11312190ec66665d361ff07a7c70221b78a","commit_date":"2026-10-23T19:24:02+08:00","tree":"3be7dcee9a5fad9236e72b24299a5c3c56615207","files":237,"git_submodules":[{"path":"Gomocalc","commit":"7710eddd34a8761fb183fb77b1bc685cdda1619c","included_here":false},{"path":"Networks","commit":"7eeb19b55219a48138756293f92211a1539bab4d","included_here":false},{"path":"Trainer","commit":"3641196344856432c599d1c59e314e345dc7d1dd","included_here":false}]},{"path":"repos/rapfi-trainer","source":"https://github.com/dotb1ue/pytorch-nnue-trainer.git","branch_or_ref":"master","commit":"3aaf991663bd415fae10618588acf6eead7e35de","commit_date":"2026-10-30T05:21:23+08:00","tree":"3e4da6f65d5d9106c96f0779ce008fee667f8584","files":131,"git_submodules":[]},{"path":"repos/rapfi-trainer-engine-pinned","source":"https://github.com/dotb1ue/pytorch-nnue-trainer.git","branch_or_ref":"fixed Git submodule commit (of packaged Rapfi)","commit":"3641196344856432c599d1c59e314e345dc7d1dd","commit_date":"2025-07-10T13:31:34+08:00","tree":"7d3e28183883899f4fbec1ae246e464051bad204","files":56,"git_submodules":[]},{"path":"repos/stockfish-datagen","source":"https://github.com/official-stockfish/Stockfish.git","branch_or_ref":"tools","commit":"9a4c7cf4e311f8d9526b79295b80c4d0464c07cf","commit_date":"2023-04-25T19:21:29+02:00","tree":"874bab48f52123bfdf97f4e85dc986f70758c1e6","files":99,"git_submodules":[]},{"path":"repos/stockfish-nnue-pytorch","source":"https://github.com/official-stockfish/nnue-pytorch.git","branch_or_ref":"master","commit":"4582ecc6542b10e603db24b5c930abc2018e6271","commit_date":"2026-11-30T08:49:24+01:00","tree":"e775afad323d188f2c729c2ffbc8850f20ecbf73","files":229,"git_submodules":[]},{"path":"repos/stockfish-nnue-pytorch-wiki","source":"https://github.com/official-stockfish/nnue-pytorch.wiki.git","branch_or_ref":"master","commit":"011efa7d60cd437f72e404f1419d01ff8d137080","commit_date":"2026-11-21T15:27:23+01:00","tree":"fe759628325ad5e7d619a64a9979f22914919b00","files":8,"git_submodules":[]}],"documents":[{"path":"papers/Rapfi_2503.13178v1.pdf","source":"https://arxiv.org/pdf/2503.13178v1","note":"Original PDF, 15 pages, arXiv:2503.13178v1","sha256":"aa6dc41915384691421571796a47124578ae83015598de27a34b7fc86dace659","bytes":1287205},{"path":"papers/Rapfi_2503.13178v1.txt","source":"https://arxiv.org/pdf/2503.13178v1","note":"Local pdftotext extraction; consult PDF for figures/equations","sha256":"1da6533fd7c50bcfff923c9aaa9cc31c81507d9390540a8215c3734f0135c598","bytes":64559},{"path":"docs/pikafish-self-learning.html","source":"https://www.pikafish.com/wiki/en/faq/self-learning.html","note":"HTML snapshot","sha256":"b41f58845a168c5e15b4ac0592a1f23e5d67979f06536c84500f97ac3b839dd7","bytes":49357},{"path":"docs/pikafish-evaluation.html","source":"https://www.pikafish.com/wiki/en/reference/evaluation.html","note":"HTML snapshot","sha256":"6b08ff7dc47b87dbfae8146dcf188b05aee75a33f9d2eaa6a4a7e87322366caf","bytes":58982},{"path":"docs/pikafish-nnue.html","source":"https://www.pikafish.com/wiki/en/faq/nnue.html","note":"HTML snapshot","sha256":"f1aa6990cfc7a51804e616e5dbf44d16010d9a91a09405e782a674a5ccc17811","bytes":54112}],"unavailable":[{"source":"https://github.com/official-pikafish/pikafish-nnue-pytorch","status":"Git access requested authentication; public source could not be verified/downloaded."}],"historical_inventory":"Earlier reports confirm local Pikafish, nnue-pytorch, KataGomo/AnimalChess2025 and Misty reference code; original 59-item resource-inventory.json not available here; earlier Rapfi/Fairy status unverified."}')

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def git(path, *args):
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    return subprocess.run(
        ["git", "-C", str(path), *args], env=env, check=True,
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=180
    ).stdout.strip()

def fetch_repo(base, spec):
    dest = base / spec["path"]
    if dest.exists():
        if not (dest / ".git").is_dir():
            raise RuntimeError("目标路径已存在但不是本脚本创建的 Git 快照；不覆盖")
        actual = git(dest, "rev-parse", "HEAD")
        tree = git(dest, "rev-parse", "HEAD^{tree}")
        if actual != spec["commit"] or tree != spec["tree"]:
            raise RuntimeError(f"目标仓库版本不匹配：{actual}；不覆盖")
        if git(dest, "status", "--porcelain"):
            raise RuntimeError("目标仓库工作树已修改；不覆盖")
        return {"status":"already_present_verified", "commit":actual}
    dest.parent.mkdir(parents=True, exist_ok=True)
    # 临时目录中下载并校验，成功之后才移动到最终路径。
    with tempfile.TemporaryDirectory(prefix=".nnue-source-", dir=dest.parent) as temp:
        tmp = Path(temp) / "repo"
        tmp.mkdir()
        git(tmp, "init", "--quiet")
        git(tmp, "remote", "add", "origin", spec["source"])
        git(tmp, "fetch", "--depth=1", "--no-tags", "origin", spec["commit"])
        git(tmp, "checkout", "--detach", "--quiet", "FETCH_HEAD")
        actual = git(tmp, "rev-parse", "HEAD")
        tree = git(tmp, "rev-parse", "HEAD^{tree}")
        if actual != spec["commit"] or tree != spec["tree"]:
            raise RuntimeError("commit/tree 校验失败")
        if dest.exists():
            raise RuntimeError("下载过程中目标路径已出现；不覆盖")
        tmp.rename(dest)
    return {"status":"downloaded_verified", "commit":actual, "tree":tree}

def fetch_doc(base, spec):
    dest = base / spec["path"]
    if dest.exists():
        actual = sha256(dest)
        if actual == spec["sha256"]:
            return {"status":"already_present_verified","sha256":actual}
        if dest.suffix == ".html" and dest.stat().st_size > 0:
            return {"status":"existing_html_differs_from_snapshot_not_overwritten","sha256":actual}
        raise RuntimeError("已有文件与原快照哈希不同；不覆盖")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".nnue-doc-", dir=dest.parent) as temp:
        tmp = Path(temp) / dest.name
        request = urllib.request.Request(spec["source"],headers={"User-Agent":"NNUE-reference-research/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response, tmp.open("wb") as f:
            shutil.copyfileobj(response,f)
        actual = sha256(tmp)
        if dest.suffix == ".pdf":
            with tmp.open("rb") as f:
                if f.read(5) != b"%PDF-":
                    raise RuntimeError("响应并非 PDF")
            if actual != spec["sha256"]:
                raise RuntimeError("PDF SHA-256 与原始快照不同；不保存为已验证文件")
        elif dest.suffix == ".html":
            test = tmp.read_bytes().lower()
            if b"<html" not in test and b"<!doctype html" not in test:
                raise RuntimeError("响应并非 HTML 文档")
        if dest.exists():
            raise RuntimeError("下载过程中目标路径已出现；不覆盖")
        tmp.rename(dest)
    status = "downloaded_verified" if actual == spec["sha256"] else "downloaded_html_snapshot_changed"
    return {"status":status,"sha256":actual,"expected_sha256":spec["sha256"]}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="nnue-reference-supplement-2026-12-01",
                        help="独立输出目录（不覆盖旧资源）")
    parser.add_argument("--only", action="append", default=[],
                        help="仅下载指定相对路径，如 repos/rapfi-trainer，可重复")
    parser.add_argument("--dry-run", action="store_true",help="只打印固定版本清单，不访问网络")
    args = parser.parse_args()
    base = Path(args.output).expanduser().resolve()
    docs = [d for d in MANIFEST["documents"] if not d["path"].endswith(".txt")]
    tasks = [("repo",x) for x in MANIFEST["repositories"]] + [("doc",x) for x in docs]
    names = {x["path"] for _,x in tasks}
    unknown = set(args.only) - names
    if unknown:
        parser.error("未知资源：" + ", ".join(sorted(unknown)))
    tasks = [(kind,x) for kind,x in tasks if not args.only or x["path"] in args.only]
    print("输出目录：",base)
    for kind,x in tasks:
        print(" ",x["path"],x.get("commit",x.get("sha256","")),x["source"])
    if args.dry_run:
        return 0
    if any(kind=="repo" for kind,_ in tasks) and not shutil.which("git"):
        parser.error("请先在联网设备安装 Git")
    base.mkdir(parents=True,exist_ok=True)
    results=[]
    for kind,spec in tasks:
        print(f"\n[{kind}] {spec['path']}",flush=True)
        row={"path":spec["path"],"source":spec["source"]}
        for attempt in range(2):
            try:
                row.update(fetch_repo(base,spec) if kind=="repo" else fetch_doc(base,spec))
                row.pop("error", None)
                break
            except Exception as exc:
                entry=str(exc)
                if isinstance(exc,subprocess.CalledProcessError):
                    entry=(exc.stderr or str(exc)).strip()
                row.update(status="failed",error=entry)
                if attempt==0 and not (base/spec["path"]).exists():
                    print("  首次失败，5 秒后重试：",entry,flush=True)
                    time.sleep(5)
                else:
                    break
        print("  "+row["status"],row.get("error",""),flush=True)
        results.append(row)
    # PDF 转文本是可选处理步骤；ZIP 内已经包含由原 PDF 抽取的版本。
    pdf=base/"papers/Rapfi_2503.13178v1.pdf"
    txt=base/"papers/Rapfi_2503.13178v1.txt"
    if pdf.exists() and not txt.exists() and shutil.which("pdftotext"):
        with tempfile.TemporaryDirectory(prefix=".nnue-pdf-",dir=pdf.parent) as temp:
            p=Path(temp)/txt.name
            try:
                subprocess.run(["pdftotext","-layout",str(pdf),str(p)],check=True,timeout=60)
                if not txt.exists(): p.rename(txt)
                results.append({"path":str(txt.relative_to(base)),"status":"locally_extracted","sha256":sha256(txt)})
            except (subprocess.SubprocessError,OSError) as exc:
                results.append({"path":str(txt.relative_to(base)),"status":"optional_text_extraction_failed","error":str(exc)})
    stamp=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report=base/f"download-report-{stamp}.json"
    report.write_text(json.dumps({"expected_manifest":MANIFEST,"results":results},
                                 ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    failed=[r for r in results if r["status"]=="failed"]
    print("\n下载记录：",report)
    print("失败资源：",len(failed))
    print("注意：HTML 文档可随网站更新；与原快照不同的 HTML 已明确记录。仓库固定 commit/tree；不自动拉取 Git 子模块。")
    return int(bool(failed))

if __name__=="__main__":
    sys.exit(main())
