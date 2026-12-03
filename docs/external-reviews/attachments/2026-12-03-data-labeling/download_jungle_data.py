#!/usr/bin/env python3
"""Acquire supplementary Jungle Chess research data (Python 3.9+, standard library).

No KataGo 12.63 GB re-download. No automated BrainKing archived-game access:
its robots.txt forbids those URLs. Import only locally supplied, permitted files.
Public web collection checks robots.txt, paces requests and never bypasses blocks.
Raw files, checksums, normalized candidate game records, and errors are retained.
Normalized moves are NOT validated legal positions or NNUE training labels.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser
import zipfile
import io

UA = "JungleNNUEResearch/1.0"
MIST_STUDIES = {
    "4UhOMlsE": 52,
    "xzzhAld5": 6,
}
OPENML_MAIN = 41027
OPENML_SUBSETS = (40999, 41001, 41002, 41003, 41004, 41005, 41007)
OPENML_FALLBACK = "https://www.openml.org/data/download/18631418/jungle_chess_2pcs_raw_endgame_complete.arff"
SUSTECH_BASE = "https://raw.githubusercontent.com/Layheng-Hok/Jungle-Chess/main/database/"
LEIDEN_BASE = "https://liacs.leidenuniv.nl/~visjk/doushouqi/"
BRAIN_TOURNAMENT = "https://brainking.com/en/Tournaments?tri=22041"
BRAIN_GAME = "https://brainking.com/en/ArchivedGame?g=1491401"
BRAIN_RULES = "https://brainking.com/en/GameRules?tp=56"
MOVE = re.compile(r"(?<![A-Za-z0-9])([a-g][1-9])\s*([-x×])\s*([a-g][1-9])(?![A-Za-z0-9])", re.I)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def write_json(path, obj):
    atomic_write(path, (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode())


class Page(HTMLParser):
    def __init__(self, source):
        super().__init__(convert_charrefs=True)
        self.links = []
        self.parts = []
        self.skip = 0
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in ("script", "style"):
            self.skip += 1
        if self.skip:
            return
        if tag == "a" and attrs.get("href"):
            self.links.append(attrs["href"])
        if tag in ("p", "br", "tr", "li", "h1", "h2", "td", "div"):
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip = max(0, self.skip - 1)
        elif not self.skip and tag in ("p", "tr", "li", "td", "h1", "h2", "div"):
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)

    @property
    def text(self):
        return re.sub(r"\s+", " ", "".join(self.parts)).strip()


def text_of(source):
    return Page(source).text


def moves_in(text):
    return [a.lower() + b.lower() for a, _, b in MOVE.findall(text)]


def parse_mist_study(source, study):
    ids = []
    for link in Page(source).links:
        path = urlparse(urljoin(f"https://mistboard.com/study/{study}", link)).path
        m = re.fullmatch(r"/study/" + re.escape(study) + r"/([A-Za-z0-9_-]+)", path)
        if m and m[1] not in ids:
            ids.append(m[1])
    return ids


def parse_mist_chapter(source, study, chapter):
    # Use actual SSR Moves list, not commentary or navigation.
    section = re.search(r"<h2[^>]*>\s*Moves\s*</h2>\s*<ol[^>]*>(.*?)</ol>", source, re.I | re.S)
    if not section:
        raise ValueError("Missing server-rendered Moves list")
    items = re.findall(r"<li[^>]*>(.*?)</li>", section[1], re.I | re.S)
    moves = []
    for item in items:
        mm = moves_in(text_of(item))
        if len(mm) != 1:
            raise ValueError("Unexpected move notation in chapter")
        moves.extend(mm)
    title_match = re.search(r"<h1[^>]*>(.*?)</h1>", source, re.I | re.S)
    title = text_of(title_match[1]) if title_match else ""
    count = re.search(r"\b(\d+)\s+moves?\b", text_of(source), re.I)
    if not moves or (count and int(count[1]) != len(moves)):
        raise ValueError(f"Move count mismatch: extracted {len(moves)}, advertised {count[1] if count else '?'}")
    fen = re.search(r"FEN:\s*<code[^>]*>(.*?)</code>", source, re.I | re.S)
    return {
        "schema": "candidate_game_v1",
        "source": "mistboard",
        "source_game_id": f"{study}/{chapter}",
        "source_url": f"https://mistboard.com/study/{study}/{chapter}",
        "title": title,
        "moves": moves,
        "move_encoding": "from_to_coordinates_a1_g9",
        "source_initial_state": "unverified_source_start",
        "source_rules_note": "historical rules may differ (e.g. tiger horizontal jump, draw clock, ranks)",
        "source_final_fen_unverified": text_of(fen[1]) if fen else None,
        "legal_replay_verified": False,
        "label_status": "unlabeled_candidate",
    }


def parse_brainking_local(source):
    page = text_of(source)
    if not re.search(r"\bJungle\s*\(", page) or re.search(r"\bBig Jungle\s*\(", page):
        raise ValueError("Not an identified 7x9 Jungle archive page")
    gid = re.search(r"Game ID:\s*(\d+)", page, re.I)
    marker = re.search(r"Game notation", page, re.I)
    if not gid or not marker:
        raise ValueError("Missing game ID or game notation section")
    moves = moves_in(page[marker.end():])
    if not moves:
        raise ValueError("No move sequence found; check that notation is visible")
    reason = None
    for pattern, name in [
        (r"timed out", "timeout"), (r"resigned", "resignation"),
        (r"entered opponent.?s lair", "den_entry"), (r"drawn|draw game", "draw_unverified")
    ]:
        if re.search(pattern, page[gid.end():marker.start()], re.I):
            reason = name
            break
    return {
        "schema": "candidate_game_v1",
        "source": "brainking_local_authorized",
        "source_game_id": gid[1],
        "source_url": "https://brainking.com/en/ArchivedGame?g=" + gid[1],
        "moves": moves,
        "move_encoding":"from_to_coordinates_a1_g9",
        "source_initial_state":"unverified_source_start",
        "source_termination_hint":reason,
        "source_rules_note":"BrainKing rules differ; replay under pinned target rules",
        "legal_replay_verified":False,
        "label_status":"unlabeled_candidate",
    }


def arff_rows(data):
    # Preserve original ARFF. This is a sanity count, not a conversion.
    text = data.decode("utf-8-sig")
    header, sep, body = re.split(r"(?im)^\s*(@data)\s*$", text, maxsplit=1) if re.search(r"(?im)^\s*@data\s*$", text) else ("", "", "")
    if not sep or "@relation" not in header.lower() or "@attribute" not in header.lower():
        raise ValueError("Not a recognizable ARFF file")
    return sum(1 for line in body.splitlines() if line.strip() and not line.lstrip().startswith("%"))


class Collector:
    def __init__(self, args):
        self.args = args
        self.root = Path(args.output).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest = self.root / "manifest.jsonl"
        self.count = collections.Counter()
        self.failures = []
        self.last = {}
        self.robots = {}
        self.blocked = set()
        self.requests = 0

    def event(self, status, source, **fields):
        row = {"time_utc": now(), "status": status, "source": source, **fields}
        with self.manifest.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.count[status] += 1
        if status in ("error", "blocked"):
            self.failures.append(row)
            print(f"[{status}] {source}: {fields.get('error', '')}", file=sys.stderr)

    def request(self, url, limit):
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.hostname:
            raise ValueError("Only HTTPS URLs are accepted")
        host = parsed.hostname
        if host in self.blocked:
            raise RuntimeError(f"Host blocked in current run: {host}")
        if self.requests >= self.args.max_requests:
            raise RuntimeError("Request budget reached")
        delay = max(self.args.delay, 1.0)
        time.sleep(max(0.0, delay - (time.monotonic() - self.last.get(host, 0))))
        self.last[host] = time.monotonic()
        self.requests += 1
        req = Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
        try:
            with urlopen(req, timeout=self.args.timeout) as resp:
                data = resp.read(limit + 1)
                if len(data) > limit:
                    raise ValueError(f"Response exceeds size limit ({limit} bytes)")
                return data, resp.geturl()
        except HTTPError as e:
            if e.code in (401, 403, 429):
                self.blocked.add(host)
            raise

    def allowed(self, url):
        p = urlparse(url)
        origin = f"{p.scheme}://{p.netloc}"
        if origin not in self.robots:
            robot_url = origin + "/robots.txt"
            raw = self.root / "raw" / "robots" / (p.hostname + ".txt")
            try:
                # Recheck live each run instead of relying on stale policy.
                data, _ = self.request(robot_url, 1024 * 1024)
                atomic_write(raw, data)
                rp = RobotFileParser()
                rp.set_url(robot_url)
                rp.parse(data.decode("utf-8", errors="replace").splitlines())
                self.robots[origin] = rp
            except HTTPError as e:
                if e.code == 404:
                    self.robots[origin] = True
                else:
                    self.robots[origin] = False
            except Exception:
                self.robots[origin] = False
        rule = self.robots[origin]
        return rule is True or (isinstance(rule, RobotFileParser) and rule.can_fetch(UA, url))

    def fetch(self, source, url, relpath, *, web=False, limit=32 * 1024 * 1024, validator=None):
        path = self.root / relpath
        if path.is_file():
            data = path.read_bytes()
            try:
                if validator:
                    validator(data)
                self.event("cached", source, url=url, path=str(relpath), bytes=len(data), sha256=sha(data))
                return data
            except Exception:
                # Do not silently reuse a corrupt local response.
                self.event("error", source, url=url, path=str(relpath), error="Cached file failed validation; remove or inspect it before retry")
                return None
        try:
            if web and not self.allowed(url):
                self.event("blocked", source, url=url, error="robots.txt disallows or could not be verified")
                return None
            data, final_url = self.request(url, limit)
            if web and urlparse(final_url).netloc != urlparse(url).netloc:
                raise ValueError("Unexpected cross-host redirect on web collection")
            if validator:
                validator(data)
            atomic_write(path, data)
            self.event("downloaded", source, url=url, final_url=final_url, path=str(relpath), bytes=len(data), sha256=sha(data))
            print(f"[ok] {relpath}", flush=True)
            return data
        except Exception as e:
            self.event("error", source, url=url, path=str(relpath), error=f"{type(e).__name__}: {e}")
            return None

    def candidate(self, record, raw_rel):
        record["raw_path"] = str(raw_rel)
        key = record["source"] + "_" + re.sub(r"[^A-Za-z0-9_-]", "_", record["source_game_id"])
        write_json(self.root / "candidates" / (key + ".json"), record)
        self.event("parsed_candidate", record["source"], game_id=record["source_game_id"], plies=len(record["moves"]), path=f"candidates/{key}.json")

    def mistboard(self):
        processed = 0
        for study, expected in MIST_STUDIES.items():
            url = f"https://mistboard.com/study/{study}"
            rel = Path("raw/mistboard") / f"{study}.html"
            raw = self.fetch("mistboard", url, rel, web=True)
            if not raw:
                continue
            ids = parse_mist_study(raw.decode("utf-8"), study)
            if len(ids) != expected:
                self.event("error", "mistboard", url=url, error=f"Study has {len(ids)} discovered chapters; expected {expected}. Verify manually.")
            for chapter in ids:
                if self.args.mistboard_limit and processed >= self.args.mistboard_limit:
                    return
                processed += 1
                rel = Path("raw/mistboard") / study / (chapter + ".html")
                child_url = url + "/" + chapter
                raw_child = self.fetch("mistboard", child_url, rel, web=True)
                if not raw_child:
                    continue
                try:
                    record = parse_mist_chapter(raw_child.decode("utf-8"), study, chapter)
                    self.candidate(record, rel)
                except Exception as e:
                    self.event("error", "mistboard", url=child_url, error=f"Parse failed: {e}")

    def openml(self):
        ids = [OPENML_MAIN] + (list(OPENML_SUBSETS) if self.args.openml_subsets else [])
        for did in ids:
            meta_url = f"https://api.openml.org/api/v1/json/data/{did}"
            rel_meta = Path("raw/openml") / str(did) / "metadata.json"
            raw = self.fetch("openml", meta_url, rel_meta, validator=lambda b: json.loads(b)["data_set_description"])
            desc = {}
            if raw:
                desc = json.loads(raw)["data_set_description"]
                if not desc.get("name", "").startswith("jungle_chess_2pcs_") or str(desc.get("id")) != str(did):
                    self.event("error", "openml", dataset_id=did, error="Unexpected dataset identity")
                    continue
            url = desc.get("url")
            if not url and did == OPENML_MAIN:
                url = OPENML_FALLBACK
            if not url:
                self.event("error", "openml", dataset_id=did, error="Dataset download URL unavailable")
                continue
            if url.startswith("http://"):
                url = "https://" + url[len("http://"):]
            if urlparse(url).hostname not in ("openml.org", "www.openml.org", "api.openml.org"):
                self.event("error", "openml", dataset_id=did, error="Unexpected metadata URL host")
                continue
            rel = Path("raw/openml") / str(did) / "dataset.arff"
            def validate(b):
                rows = arff_rows(b)
                if did == OPENML_MAIN and rows != 44819:
                    raise ValueError(f"Expected 44819 rows, got {rows}")
                digest = desc.get("md5_checksum")
                if digest and hashlib.md5(b).hexdigest().lower() != digest.lower():
                    raise ValueError("OpenML published MD5 mismatch")
            data = self.fetch("openml", url, rel, validator=validate)
            if not data and did == OPENML_MAIN and url != OPENML_FALLBACK:
                data = self.fetch("openml", OPENML_FALLBACK, rel, validator=validate)
            if data:
                self.event("validated_dataset", "openml", dataset_id=did, rows=arff_rows(data), path=str(rel), source_label="exact_endgame_class_under_source_rules_not_V201_soft_label")

    def sustech(self):
        def xlsx(b):
            with zipfile.ZipFile(io.BytesIO(b)) as z:
                if "xl/workbook.xml" not in z.namelist() or z.testzip() is not None:
                    raise ValueError("Invalid XLSX")
        def pos(b):
            t = b.decode("utf-8-sig")
            if len(t) < 100 or "<html" in t[:500].lower():
                raise ValueError("Invalid board positions text")
        self.fetch("sustech", SUSTECH_BASE + "Engine%20Testing%20Record.xlsx", "raw/sustech/Engine Testing Record.xlsx", validator=xlsx)
        self.fetch("sustech", SUSTECH_BASE + "board_positions.txt", "raw/sustech/board_positions.txt", validator=pos)

    def leiden(self):
        for name in ("index.html", "about.html", "development.html", "create.html"):
            url = LEIDEN_BASE if name == "index.html" else LEIDEN_BASE + name
            self.fetch("leiden_reference", url, "raw/leiden/" + name, web=True)
        for name in ("bnaic2013.pdf", "icga2014a.pdf"):
            self.fetch("leiden_reference", "https://liacs.leidenuniv.nl/~visjk/" + name, "raw/leiden/" + name,
                       web=True, validator=lambda b: b.startswith(b"%PDF-") or (_ for _ in ()).throw(ValueError("Not PDF")))
        # No confirmed public archive of actual games; do not guess IDs or endpoints.

    def brainking(self):
        # The website currently disallows automated access to archived games.
        # This path records leads and optionally imports user-supplied local HTML.
        write_json(self.root / "brainking_access.json", {
            "status":"manual_or_owner_authorized_export_required",
            "rules_statistics":BRAIN_RULES,
            "example_game":BRAIN_GAME,
            "tournament_index":BRAIN_TOURNAMENT,
            "player_finished_games":"https://brainking.com/en/Profile?p=1&tp=56&u=2118",
            "robots":"https://brainking.com/robots.txt",
            "contact":"https://brainking.com/en/Contact",
            "note":"Do not automate archived game retrieval, guess IDs, change locale or bypass robots; ask owner for research export or use permitted local HTML.",
            "site_total_2026_12_02":11381,
            "actual_obtained_game_count":None,
        })
        if not self.args.brainking_local_dir:
            self.event("reference_only", "brainking", reason="No local authorized archive supplied; automated ArchivedGame retrieval disabled")
            return
        source_dir = Path(self.args.brainking_local_dir).expanduser().resolve()
        if not source_dir.is_dir():
            self.event("error", "brainking_local", error=f"Not a directory: {source_dir}")
            return
        for p in sorted(source_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in (".htm", ".html"):
                continue
            try:
                data = p.read_bytes()
                record = parse_brainking_local(data.decode("utf-8-sig"))
                rel = Path("raw/brainking_local") / (record["source_game_id"] + "_" + sha(data)[:12] + ".html")
                atomic_write(self.root / rel, data)
                self.event("local_import", "brainking", path=str(rel), bytes=len(data), sha256=sha(data))
                self.candidate(record, rel)
            except Exception as e:
                self.event("error", "brainking_local", file=str(p), error=str(e))

    def finish(self):
        records = []
        for p in sorted((self.root / "candidates").glob("*.json")):
            try:
                records.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception as e:
                self.event("error", "candidate", file=str(p), error=str(e))
        atomic_write(self.root / "candidate_games.jsonl", b"".join((json.dumps(obj, ensure_ascii=False) + "\n").encode() for obj in records))
        summary = {
            "created_utc": now(), "network_requests_this_run": self.requests,
            "events_this_run": dict(self.count),
            "candidate_games_all_runs": len(records),
            "candidate_plies_all_runs": sum(len(x["moves"]) for x in records),
            "candidate_games_by_source": dict(collections.Counter(x["source"] for x in records)),
            "failures_this_run": self.failures,
            "notice": "Candidate moves are unverified, not ready-to-train. OpenML source labels are not V201 soft labels. Verify source rights before reuse/redistribution.",
            "sources_not_downloadable": {
                "brainking":"ArchivedGame blocked by robots; local import only",
                "gamerz_pbm":"historical service verified but public game archive not found",
                "leiden_game_archive":"site logs games; no confirmed public log download",
                "katago_12gb":"already held, intentionally excluded",
                "mistboard_200_katago_misty":"already held, intentionally excluded",
            },
        }
        write_json(self.root / "summary.json", summary)
        print(json.dumps({k: v for k, v in summary.items() if k != "failures_this_run"}, ensure_ascii=False, indent=2))
        return 1 if self.failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="jungle-extra-data")
    parser.add_argument("--sources", default="openml,mistboard,sustech,leiden,brainking",
                        help="Comma-separated sources; brainking only creates leads or imports local HTML")
    parser.add_argument("--openml-subsets", action="store_true", help="Also download 7 overlapping OpenML subset datasets")
    parser.add_argument("--brainking-local-dir", help="Directory of manually saved/owner-authorized local BrainKing HTML")
    parser.add_argument("--mistboard-limit", type=int, default=0, help="Max chapter pages per run; 0 = all 58")
    parser.add_argument("--delay", type=float, default=2.0, help="Minimum seconds between same-host requests (>=1)")
    parser.add_argument("--timeout", type=float, default=35.0)
    parser.add_argument("--max-requests", type=int, default=160)
    args = parser.parse_args()
    if args.delay < 1 or args.timeout <= 0 or args.max_requests < 1 or args.mistboard_limit < 0:
        parser.error("Invalid delay/timeout/limits")
    requested = [x.strip() for x in args.sources.split(",") if x.strip()]
    known = {"openml", "mistboard", "sustech", "leiden", "brainking"}
    if not requested or not set(requested) <= known:
        parser.error("Unknown source. Choose from " + ", ".join(sorted(known)))
    c = Collector(args)
    try:
        for source in dict.fromkeys(requested):
            getattr(c, source)()
    except KeyboardInterrupt:
        c.event("error", "run", error="Interrupted; rerun with same output to use cached files")
    except Exception as exc:
        c.event("error", "run", error=f"{type(exc).__name__}: {exc}")
    return c.finish()


if __name__ == "__main__":
    sys.exit(main())
