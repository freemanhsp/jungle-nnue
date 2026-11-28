#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download public Dou Shou Qi research material. Python 3.10+; no code built/run."""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://liacs.leidenuniv.nl/~visjk/doushouqi/"
DATASET = "sigmoid/katago-animalchess-2025"
REPOS = [
    ("katagomo-main", "hzyhhzy/KataGomo", None),
    ("katago-animalchess", "hzyhhzy/KataGomo", "AnimalChess2025"),
    ("dandelion", "lxsgx23/Dandelion-Chess", None),
    ("misty-jungle", "brianhliou/misty-jungle", None),
    ("doushouqi-nnue-demo", "scikie/doushouqi-engine", None),
    ("doushouqi-alphazero", "gaieepo/doushouqi", None),
    ("netcan-animalchess", "netcan/AnimalChess", None),
    ("pikafish", "official-pikafish/Pikafish", None),
    ("stockfish", "official-stockfish/Stockfish", None),
    ("nnue-pytorch", "official-stockfish/nnue-pytorch", None),
    ("katago-original", "lightvector/KataGo", None),
]
FILES = [
    ("papers/2013_Complexity_and_Retrograde_Analysis.pdf", "https://ml.informatik.uni-freiburg.de/wp-content/uploads/papers/13-BNAIC-Complexity.pdf", "pdf"),
    ("papers/2014_Endgame_Analysis_of_Dou_Shou_Qi.pdf", "https://arxiv.org/pdf/1604.07312", "pdf"),
    ("papers/2014_Endgame_Analysis_published_copy.pdf", "https://liacs.leidenuniv.nl/~visjk/icga2014a.pdf", "pdf"),
    ("papers/2013_Complexity_presentation.pdf", "https://ml.informatik.uni-freiburg.de/wp-content/uploads/papers/13-BNAIC-Complexity-slides.pdf", "pdf"),
    ("papers/2014_Solving_Jungle_Checkers.pdf", "https://theses.liacs.nl/pdf/2013-2014BasvanBoven.pdf", "pdf"),
    ("matches/katago-vs-misty-2026-09-21.jsonl", "https://mistboard.com/jungle-games/katago-vs-misty-2026-09-21.jsonl", "jsonl"),
    ("reports/katago_vs_misty.html", "https://mistboard.com/blog/katago-jungle", "html"),
    ("reports/misty_jungle_engine.html", "https://mistboard.com/blog/dou-shou-qi-engine", "html"),
    ("reports/mistboard_rules.html", "https://mistboard.com/rules/jungle", "html"),
    ("reports/katagomo_research_archive.html", "https://hzyhhzy.github.io/boardgames/games.html", "html"),
    ("reports/nnue_features.html", "https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/features.html", "html"),
    ("reports/nnue_principles.html", "https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html", "html"),
    ("bagheera/development.html", BASE + "development.html", "html"),
    ("bagheera/about.html", BASE + "about.html", "html"),
    ("bagheera/retrograde.tgz", BASE + "bin/retrograde.tgz", "gzip"),
]
# Source names from the Leiden University development page; some old URLs may be 404.
BAGHEERA = {
    "core": "location.h move.h movement.h pieces.h position.h position.cc terrain.h types.h zobrist.h",
    "interface": "core_extensions.h cstdio_interface.h jlkiss64.h options.h",
    "engine": "alphabeta.cc engine.cc engine_types.h evaluation.h iterative_deepening.cc main.cc negamax.cc negascout.cc perft.cc quiescence.cc search.h search.cc timer.h transposition.h",
}
RELEASES = [
    ("katago-animalchess", "hzyhhzy/KataGomo", "AnimalChess20250216"),
    ("dandelion-v3.1", "lxsgx23/Dandelion-Chess", "v3.1"),
    ("dandelion-latest", "lxsgx23/Dandelion-Chess", "latest"),
    ("dandelion-v4-if-public", "lxsgx23/Dandelion-Chess", "find-v4"),
    ("misty-jungle-latest", "brianhliou/misty-jungle", "latest"),
]
LINKS = {
    "KataGo AnimalChess branch": "https://github.com/hzyhhzy/KataGomo/tree/AnimalChess2025",
    "KataGo AnimalChess release": "https://github.com/hzyhhzy/KataGomo/releases/tag/AnimalChess20250216",
    "KataGo fork release index (alternate entry)": "https://github.com/hzyhhzy/KataGomo_fork/releases",
    "Dandelion releases": "https://github.com/lxsgx23/Dandelion-Chess/releases",
    "Dandelion v3.1": "https://github.com/lxsgx23/Dandelion-Chess/releases/tag/v3.1",
    "ModelScope dataset": "https://www.modelscope.cn/datasets/" + DATASET,
    "MistyJungle releases": "https://github.com/brianhliou/misty-jungle/releases",
    "Mistboard online play": "https://mistboard.com/?play=computer&gameSpecId=jungle",
    "Leiden project": BASE + "development.html",
    "Endgame article citation": "https://arxiv.org/abs/1604.07312",
    "Original journal DOI": "https://doi.org/10.3233/ICG-2014-37208",
}
USER_AGENT = "JungleChessResearchDownloader/1.0"
ROOT = None
RESULTS = []
DOWNLOAD_ATTEMPTS = 2
DATASET_REVISION = None
DATASET_WORKERS = 4
FILE_TIMEOUT = 300
DATASET_TIMEOUT = 3600
PINNED_DATASET_REVISION = "b327bb2a17fffb306b01514adc2115dba9f681e4"
PINNED_DATASET_SHA256 = "6dd2f24d4573ea60774b5e3b268bfa142d2a35f1a4a536e462a421de864494e1"

def configure_environment():
    # Some python.org macOS installations have no bundled CA file. Keep TLS verification.
    if sys.platform == "darwin" and not os.environ.get("SSL_CERT_FILE") and ssl.get_default_verify_paths().cafile is None:
        system_ca = Path("/etc/ssl/cert.pem")
        if system_ca.is_file():
            os.environ["SSL_CERT_FILE"] = str(system_ca)
            os.environ.setdefault("REQUESTS_CA_BUNDLE", str(system_ca))
    # Reuse existing authentication for public API rate limits; never print/store the token.
    if not os.environ.get("GITHUB_TOKEN") and shutil.which("gh"):
        try:
            result = subprocess.run(["gh","auth","token"],capture_output=True,text=True,timeout=10)
            if result.returncode == 0 and result.stdout.strip():
                os.environ["GITHUB_TOKEN"] = result.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass

def run(cmd, **kw):
    print("  $", subprocess.list2cmdline([str(x) for x in cmd]), flush=True)
    subprocess.run([str(x) for x in cmd], check=True, **kw)

def record(category, name, status, source, detail=""):
    RESULTS.append({"category":category,"name":name,"status":status,"source":source,"detail":str(detail)})
    print(f"[{status}] {category}: {name}" + (f" — {detail}" if detail else ""), flush=True)

def task(category, name, source, action):
    try:
        msg = action()
        record(category, name, "OK", source, msg or "")
    except (Exception,) as e:
        record(category, name, "FAILED", source, repr(e))

def req(url, headers=None):
    request = urllib.request.Request(url, headers={"User-Agent":USER_AGENT})
    for key, value in (headers or {}).items():
        if key.lower() == "authorization":
            request.add_unredirected_header(key, value)
        else:
            request.add_header(key, value)
    return request

def github_json(api):
    headers = {"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req(api, headers), timeout=60) as f:
                return json.load(f)
        except urllib.error.HTTPError as e:
            if e.code in (401,403,404,429):
                raise
            if attempt == 2: raise
        except OSError:
            if attempt == 2: raise
        time.sleep(2 ** attempt)

def validate(path, kind=None, expected=None):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError("empty/missing file")
    if expected is not None and path.stat().st_size != expected:
        raise ValueError(f"size {path.stat().st_size} != expected {expected}")
    with path.open("rb") as f: head = f.read(1024)
    low = head.lstrip().lower()
    if kind == "pdf" and not head.startswith(b"%PDF-"):
        raise ValueError("not a PDF")
    if kind == "zip":
        if not zipfile.is_zipfile(path): raise ValueError("not a ZIP archive")
    if kind == "gzip" and not head.startswith(b"\x1f\x8b"):
        raise ValueError("not a gzip archive")
    if kind == "source" and (low.startswith(b"<!doctype html") or low.startswith(b"<html")):
        raise ValueError("HTML error response, not source")
    if kind == "html" and not (b"<html" in low or b"<!doctype html" in low):
        raise ValueError("not HTML")
    if kind == "jsonl":
        count = 0
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    if not isinstance(json.loads(line), dict): raise ValueError("not JSON records")
                    count += 1
        if count != 200: raise ValueError(f"expected 200 games, got {count}")
    if kind is None and (low.startswith(b"<!doctype html") or low.startswith(b"<html")):
        raise ValueError("HTML response instead of release asset")

def download(url, dest, kind=None, expected=None, headers=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        validate(dest, kind, expected)
        return f"already exists ({dest.stat().st_size:,} bytes)"
    part = dest.with_name(dest.name+".part")
    curl = shutil.which("curl.exe") if os.name == "nt" else shutil.which("curl")
    for attempt in range(DOWNLOAD_ATTEMPTS):
        try:
            if part.exists() and expected is not None and part.stat().st_size == expected:
                validate(part, kind, expected); part.replace(dest)
                return f"resumed ({dest.stat().st_size:,} bytes)"
            if curl:
                # Retry and resume where the HTTP server supports byte ranges.
                cmd = [curl, "-fL", "--retry","1","--retry-delay","2","--connect-timeout","10",
                       "--speed-limit","1024","--speed-time","45","--max-time",str(FILE_TIMEOUT),"--user-agent",USER_AGENT,
                       "-o",str(part)]
                private_config = []
                for key,value in (headers or {}).items():
                    if key.lower() == "authorization":
                        private_config.append("header = " + json.dumps(f"{key}: {value}"))
                    else:
                        cmd += ["-H", f"{key}: {value}"]
                if private_config:
                    cmd += ["--config", "-"]
                if part.exists() and part.stat().st_size:
                    cmd += ["-C","-"]
                try:
                    run(cmd+[url], input=("\n".join(private_config)+"\n").encode() if private_config else None)
                except subprocess.CalledProcessError as e:
                    if e.returncode in (33,36):  # Server cannot resume; restart owned .part.
                        part.unlink(missing_ok=True)
                    raise
            else:
                offset = part.stat().st_size if part.exists() else 0
                request_headers = dict(headers or {})
                if offset: request_headers["Range"] = f"bytes={offset}-"
                with urllib.request.urlopen(req(url, request_headers), timeout=90) as f:
                    resumed = offset > 0 and f.status == 206
                    if resumed and not f.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise IOError("unexpected Content-Range")
                    with part.open("ab" if resumed else "wb") as out:
                        started = time.monotonic()
                        while True:
                            block = f.read(1024*1024)
                            if not block: break
                            out.write(block)
                            if time.monotonic() - started > FILE_TIMEOUT:
                                raise TimeoutError("file download time budget exhausted; partial retained")
                    length = f.headers.get("Content-Length")
                    if length and part.stat().st_size != int(length) + (offset if resumed else 0):
                        raise IOError("incomplete response")
            try:
                validate(part, kind, expected)
            except ValueError:
                # Invalid fully downloaded response must not be resumed forever.
                part.unlink(missing_ok=True)
                raise
            part.replace(dest)
            return f"{dest.stat().st_size:,} bytes"
        except urllib.error.HTTPError as e:
            if e.code == 416 and part.exists():
                part.unlink()
            elif e.code in (401,403,404):
                raise
            if attempt == DOWNLOAD_ATTEMPTS - 1: raise
        except Exception:
            if attempt == DOWNLOAD_ATTEMPTS - 1: raise
        time.sleep(2 ** attempt)
    raise RuntimeError("download exhausted retries")

def clone_repo(name, repo, branch):
    dest = ROOT/"repos"/name
    url = f"https://github.com/{repo}.git"
    if dest.exists():
        if not (dest/".git").exists():
            raise RuntimeError(f"existing path is not a git clone: {dest}; won't overwrite")
        origin = subprocess.check_output(["git","-C",str(dest),"remote","get-url","origin"],text=True).strip()
        if origin.rstrip("/") != url:
            raise RuntimeError("existing repo origin differs; won't overwrite")
        if branch:
            actual = subprocess.check_output(["git","-C",str(dest),"branch","--show-current"],text=True).strip()
            if actual != branch: raise RuntimeError(f"existing branch {actual!r} != {branch!r}")
        sha = subprocess.check_output(["git","-C",str(dest),"rev-parse","HEAD"],text=True).strip()
        return f"existing clone, HEAD={sha}"
    archive = ROOT/"archives"/(name+".zip")
    if archive.exists():
        validate(archive,"zip")
        return archive_version(name, repo, branch, archive)
    if not shutil.which("git"):
        download(
            f"https://api.github.com/repos/{repo}/zipball"+("/"+urllib.parse.quote(branch,safe="") if branch else ""), archive,"zip")
        return archive_version(name, repo, branch, archive)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=name+".clone-", dir=dest.parent))/"repo"
    try:
        cmd = ["git","clone","--depth","1","--single-branch"]
        if branch: cmd += ["--branch",branch]
        run(cmd+[url,str(tmp)], timeout=60)
        sha = subprocess.check_output(["git","-C",str(tmp),"rev-parse","HEAD"],text=True).strip()
        tmp.rename(dest)
        return f"HEAD={sha}"
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        download(
            f"https://api.github.com/repos/{repo}/zipball"+("/"+urllib.parse.quote(branch,safe="") if branch else ""), archive,"zip")
        return archive_version(name, repo, branch, archive)
    finally:
        shutil.rmtree(tmp.parent,ignore_errors=True)

def archive_version(name, repo, branch, archive):
    versions_path = ROOT/"source-versions.json"
    versions = json.loads(versions_path.read_text(encoding="utf-8")) if versions_path.exists() else []
    with archive.open("rb") as source:
        digest = sha256(source)
    with zipfile.ZipFile(archive) as source:
        roots = {item.filename.split("/")[0] for item in source.infolist()}
    if len(roots) != 1: raise ValueError("source ZIP must have one repository root")
    root = roots.pop()
    short = root.rsplit("-",1)[-1]
    if not re.fullmatch(r"[0-9a-f]{7,40}",short): raise ValueError("ZIP root has no resolvable commit")
    previous = next((r for r in versions if r["id"] == name),None)
    if previous and previous["archive_sha256"] == digest and previous["source_url"] == f"https://github.com/{repo}" and previous["commit"].startswith(short):
        return f"existing verified source archive, commit={previous['commit']}"
    commit = github_json(f"https://api.github.com/repos/{repo}/commits/{short}")["sha"]
    if not commit.startswith(short) or not re.fullmatch(r"[0-9a-f]{40}",commit): raise ValueError("archive commit mismatch")
    version = {"id":name,"repository":repo,"source_url":f"https://github.com/{repo}","requested_ref":branch,"commit":commit,"archive_root":root,"archive_sha256":digest,"archive_bytes":archive.stat().st_size}
    versions = [r for r in versions if r["id"] != name] + [version]
    versions_path.write_text(json.dumps(sorted(versions,key=lambda r:r["id"]),indent=2)+"\n",encoding="utf-8")
    return f"verified source archive, commit={commit}"

def release(name, repo, tag):
    base = f"https://api.github.com/repos/{repo}/releases"
    if tag == "find-v4":
        candidates = github_json(base + "?per_page=100")
        matching = [r for r in candidates if not r.get("draft") and re.search(r"(?:^|[\s_-])v?4(?:[.\s_-]|$)", r.get("tag_name","")+" "+(r.get("name") or ""), re.I)]
        if not matching:
            record("release-availability",name,"NOT_LISTED",f"https://github.com/{repo}/releases",
                   "No public 4.x release found in the first 100 entries; check author's release page.")
            return "searched public releases; version 4 not listed"
        data = matching[0]
    else:
        api = base + "/" + ("latest" if tag == "latest" else "tags/"+urllib.parse.quote(tag,safe=""))
        data = github_json(api)
    actual = data["tag_name"]
    # Save each release by actual tag; duplicate requests reuse identical assets.
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", actual)
    folder = ROOT/"releases"/repo.replace("/","__")/safe
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"release_metadata.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    assets = data.get("assets",[])
    if not assets:
        raise RuntimeError(f"release {actual} has no downloadable assets; check metadata")
    failures = []
    for asset in assets:
        filename = asset["name"]
        if Path(filename).name != filename or "/" in filename or "\\" in filename or filename in (".",".."):
            failures.append(f"unsafe filename: {filename!r}"); continue
        url = asset["browser_download_url"]
        try:
            kind = "zip" if filename.lower().endswith(".zip") else None
            api_url = asset["url"]
            asset_headers = {"Accept":"application/octet-stream","X-GitHub-Api-Version":"2022-11-28"}
            if os.environ.get("GITHUB_TOKEN") and urllib.parse.urlsplit(api_url).netloc == "api.github.com":
                asset_headers["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
            try:
                result = download(api_url,folder/filename,kind,asset["size"],headers=asset_headers)
                url = api_url
            except Exception:
                result = download(url,folder/filename,kind,asset["size"])
            if asset.get("digest","") and asset["digest"].startswith("sha256:"):
                with (folder/filename).open("rb") as f:
                    digest = hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else sha256(f)
                if digest != asset["digest"].split(":",1)[1]:
                    raise ValueError("SHA256 mismatch")
            record("release-asset",repo+"/"+actual+"/"+filename,"OK",url,result)
        except Exception as e:
            failures.append(filename)
            record("release-asset",repo+"/"+actual+"/"+filename,"FAILED",url,repr(e))
    if failures: raise RuntimeError("failed assets: "+", ".join(failures))
    return f"{actual}, {len(assets)} asset(s)"

def sha256(f):
    h=hashlib.sha256()
    for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def dataset():
    dest = ROOT/"datasets"/"katago-animalchess-2025"
    dest.mkdir(parents=True,exist_ok=True)
    archive = dest/"selfplay.zip"
    if DATASET_REVISION == PINNED_DATASET_REVISION and archive.exists():
        validate(archive, "zip", 12633119439)
        with archive.open("rb") as source:
            digest = sha256(source)
        if digest != PINNED_DATASET_SHA256:
            raise ValueError("existing pinned dataset SHA256 mismatch; file preserved")
        return f"existing verified pinned dataset; SHA256={digest}"
    cli = shutil.which("modelscope")
    if not cli:
        env = ROOT/".download_tools"/"modelscope_venv"
        bin_dir = env/("Scripts" if os.name=="nt" else "bin")
        py = bin_dir/("python.exe" if os.name=="nt" else "python")
        executable = bin_dir/("modelscope.exe" if os.name=="nt" else "modelscope")
        if not py.exists(): run([sys.executable,"-m","venv",str(env)])
        if not executable.exists(): run([py,"-m","pip","install","modelscope"])
        if not executable.exists(): raise RuntimeError("modelscope CLI unavailable after install")
        cli = str(executable)
    # Re-running the official CLI reuses the local cache and completed files.
    command=[cli,"download","--dataset",DATASET,"--local_dir",str(dest)]
    if DATASET_REVISION: command += ["--revision",DATASET_REVISION]
    environment = dict(os.environ)
    environment.setdefault("MODELSCOPE_CACHE", str(ROOT/".download_tools"/"modelscope_cache"))
    environment.setdefault("MODELSCOPE_DOWNLOAD_PARALLEL_WORKERS", str(DATASET_WORKERS))
    environment.setdefault("MODELSCOPE_DOWNLOAD_TOTAL_TIMEOUT", str(DATASET_TIMEOUT))
    run(command, env=environment)
    archive = dest/"selfplay.zip"
    validate(archive, "zip", 12633119439 if DATASET_REVISION == PINNED_DATASET_REVISION else None)
    with archive.open("rb") as source:
        digest = sha256(source)
    if DATASET_REVISION == PINNED_DATASET_REVISION and digest != PINNED_DATASET_SHA256:
        raise ValueError("dataset SHA256 mismatch")
    (dest/"dataset_verification.json").write_text(json.dumps({"dataset":DATASET,"requested_revision":DATASET_REVISION,"bytes":archive.stat().st_size,"sha256":digest,"matched_pinned_sha256":DATASET_REVISION == PINNED_DATASET_REVISION},indent=2)+"\n",encoding="utf-8")
    return f"ModelScope CLI completed; selfplay.zip SHA256={digest}"

def manifest():
    fs = FILES + [(f"bagheera/{group}/{name}",BASE+"bin/"+name,"source")
                  for group,names in BAGHEERA.items() for name in names.split()]
    rows = []
    for name,repo,branch in REPOS:
        url=f"https://github.com/{repo}"+(f"/tree/{branch}" if branch else "")
        rows.append(("source",name,url,"repos/"+name+" (or archives/*.zip)"))
    for path,url,kind in fs: rows.append((kind,Path(path).name,url,path))
    for name,repo,tag in RELEASES:
        rows.append(("release",name,f"https://github.com/{repo}/releases/"+("latest" if tag=="latest" else "" if tag=="find-v4" else "tag/"+tag),"releases/"+repo.replace("/","__")+"/<tag>/"))
    rows.append(("dataset",DATASET,LINKS["ModelScope dataset"],"datasets/katago-animalchess-2025/"))
    return rows,fs

def main():
    global ROOT, DOWNLOAD_ATTEMPTS, DATASET_REVISION, DATASET_WORKERS, FILE_TIMEOUT, DATASET_TIMEOUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output","-o",type=Path,default=Path(__file__).resolve().parents[3]/"references"/"research",help="Destination directory")
    parser.add_argument("--skip-dataset",action="store_true",help="Skip potentially large ModelScope dataset")
    parser.add_argument("--skip-releases",action="store_true",help="Skip GitHub release assets")
    parser.add_argument("--only",choices=["repos","files","releases","dataset"],help="Run only this category")
    parser.add_argument("--list","--dry-run",action="store_true",help="List all configured items without downloading")
    parser.add_argument("--attempts",type=int,default=2,help="Attempts per ordinary file download; use 1 for unreachable hosts")
    parser.add_argument("--dataset-revision",default=PINNED_DATASET_REVISION,help="ModelScope revision (default: verified commit; master explicitly requests latest)")
    parser.add_argument("--dataset-workers",type=int,default=4,help="ModelScope parallel download streams (1-16)")
    parser.add_argument("--file-timeout",type=int,default=300,help="Seconds per ordinary file attempt")
    parser.add_argument("--dataset-timeout",type=int,default=3600,help="ModelScope seconds per file including retries")
    args=parser.parse_args()
    if args.attempts < 1: parser.error("--attempts must be positive")
    if not 1 <= args.dataset_workers <= 16: parser.error("--dataset-workers must be 1-16")
    if args.file_timeout < 1 or args.dataset_timeout < 1: parser.error("download timeouts must be positive")
    DOWNLOAD_ATTEMPTS=args.attempts
    DATASET_REVISION=args.dataset_revision
    DATASET_WORKERS=args.dataset_workers
    FILE_TIMEOUT=args.file_timeout
    DATASET_TIMEOUT=args.dataset_timeout
    ROOT=args.output.resolve()
    rows,files=manifest()
    if args.list:
        for category,name,url,path in rows: print(f"{category:12} {name:45} {url} -> {path}")
        return 0
    configure_environment()
    ROOT.mkdir(parents=True,exist_ok=True)
    print(f"Destination: {ROOT}\nFree disk space: {shutil.disk_usage(ROOT).free/2**30:.1f} GiB",flush=True)
    with (ROOT/"resource_manifest.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f); w.writerow(["category","name","source","relative_path"]);w.writerows(rows)
    (ROOT/"links.md").write_text("# Useful online links\n\n"+"\n".join(f"- [{name}]({url})" for name,url in LINKS.items())+"\n",encoding="utf-8")
    try:
        if args.only in (None,"repos"):
            for name,repo,branch in REPOS:
                task("repo",name,f"https://github.com/{repo}"+(f"/tree/{branch}" if branch else ""),lambda n=name,r=repo,b=branch:clone_repo(n,r,b))
        if args.only in (None,"files"):
            for path,url,kind in files:
                task("file",path,url,lambda p=path,u=url,k=kind:download(u,ROOT/p,k))
        if args.only in (None,"releases") and not args.skip_releases:
            for name,repo,tag in RELEASES:
                url=f"https://github.com/{repo}/releases/"+("latest" if tag=="latest" else "" if tag=="find-v4" else "tag/"+tag)
                task("release",name,url,lambda n=name,r=repo,t=tag:release(n,r,t))
        if args.only in (None,"dataset") and not args.skip_dataset:
            task("dataset",DATASET,LINKS["ModelScope dataset"],dataset)
    except KeyboardInterrupt:
        record("run","interrupted","FAILED","","Ctrl+C; rerun to reuse completed items")
    finally:
        report=ROOT/("download_report_"+(args.only or "all")+"_"+time.strftime("%Y%m%d-%H%M%S")+".csv")
        with report.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["category","name","status","source","detail"]);w.writeheader();w.writerows(RESULTS)
        failed=sum(r["status"]=="FAILED" for r in RESULTS)
        ok=sum(r["status"]=="OK" for r in RESULTS)
        other=len(RESULTS)-failed-ok
        print(f"\nFinished: {ok} OK, {failed} FAILED, {other} informational. Report: {report}")
    return 1 if failed else 0

if __name__=="__main__":
    sys.exit(main())
