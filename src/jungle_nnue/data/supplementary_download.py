"""Bounded, resumable acquisition of source resources; no training conversion."""
import argparse
from datetime import datetime, timezone
import hashlib
import html
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser
import zipfile

UA = 'JungleNNUEResearch/1.0'
META = 'https://api.openml.org/api/v1/json/data/41027'
ARFF = 'https://www.openml.org/data/download/18631418/jungle_chess_2pcs_raw_endgame_complete.arff'
STUDIES = {'4UhOMlsE': 52, 'xzzhAld5': 6}
BASE = 'https://raw.githubusercontent.com/Layheng-Hok/Jungle-Chess/main/database/'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path, value):
    part = path.with_suffix(path.suffix + '.part')
    part.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    part.replace(path)


class Links(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.links = []
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get('href')
        if tag == 'a' and href:
            self.links.append(href)


def chapters(raw, study):
    prefix = f'https://mistboard.com/study/{study}'
    found = []
    for href in Links(raw.decode('utf-8')).links:
        url = urljoin(prefix, href)
        parsed = urlparse(url)
        if parsed.netloc == 'mistboard.com' and re.fullmatch('/study/' + study + '/[A-Za-z0-9_-]+', parsed.path):
            canonical = 'https://mistboard.com' + parsed.path
            if canonical not in found:
                found.append(canonical)
    return found


def arff_summary(raw, expected_md5=None):
    text = raw.decode('utf-8-sig')
    parts = re.split(r'(?im)^\s*@data\s*$', text, maxsplit=1)
    if len(parts) != 2 or '@relation' not in parts[0].lower():
        raise ValueError('unrecognized ARFF header')
    attributes = re.findall(r'(?im)^\s*@attribute\s+(.+)$', parts[0])
    rows = [r for r in parts[1].splitlines() if r.strip() and not r.lstrip().startswith('%')]
    if len(rows) != 44819 or not attributes:
        raise ValueError('unexpected OpenML row count or attributes')
    if expected_md5 and hashlib.md5(raw).hexdigest().lower() != expected_md5.lower():
        raise ValueError('OpenML published MD5 mismatch')
    return {'rows': len(rows), 'attributes': attributes, 'published_md5_verified': bool(expected_md5),
            'ready_for_standard_training': False, 'reason': 'source endgame classes lack explicit complete target history'}


def chapter_moves(raw):
    """Accept only the complete, explicit Moves list, never surrounding text."""
    section = re.search(r'<h2[^>]*>\s*Moves\s*</h2>\s*<ol[^>]*>(.*?)</ol>', raw.decode('utf-8'), re.I | re.S)
    if not section:
        raise ValueError('missing explicit Moves list')
    items = re.findall(r'<li[^>]*>(.*?)</li>', section[1], re.I | re.S)
    moves = []
    for item in items:
        text = html.unescape(re.sub(r'<[^>]+>', '', item)).strip()
        match = re.fullmatch(r'([a-g][1-9])\s*[-x×]\s*([a-g][1-9])', text, re.I)
        if not match:
            raise ValueError('ambiguous or annotated move item: ' + text)
        moves.append(match[1].lower() + match[2].lower())
    if not moves:
        raise ValueError('empty Moves list')
    return moves


def verify_acquisition(output):
    root = Path(output)
    state = json.loads((root / 'acquisition.json').read_text())
    resources = state['resources']
    for entry in resources.values():
        raw = (root / entry['path']).read_bytes()
        if len(raw) != entry['bytes'] or digest(raw) != entry['sha256']:
            raise ValueError('acquisition bytes changed: ' + entry['url'])
    def read(url):
        entry = resources[url]
        if entry['http_status'] != 200 or not entry['complete']:
            raise ValueError('incomplete resource: ' + url)
        return (root / entry['path']).read_bytes()
    result = {'schema': 'jungle-supplementary-verification-v1', 'verified_resources': len(resources),
              'raw_bytes': sum(e['bytes'] for e in resources.values()), 'network_requests': 0,
              'ready_for_standard_training': False}
    if 'openml' in state['summaries']:
        metadata = json.loads(read('https://www.openml.org/api/v1/json/data/41027'))['data_set_description']
        result['openml'] = arff_summary(read(metadata['url']), metadata.get('md5_checksum'))
    chapters_checked = []
    for study in state['summaries'].get('mistboard', {}).get('studies', []):
        for url in study['chapter_urls']:
            moves = chapter_moves(read(url))
            chapters_checked.append({'source_url': url, 'plies': len(moves), 'raw_sha256': resources[url]['sha256']})
    result['mistboard'] = {'chapters': len(chapters_checked), 'notation_plies': sum(x['plies'] for x in chapters_checked),
                          'entries': chapters_checked, 'legal_replay_verified': False}
    if 'sustech' in state['summaries']:
        boards = read(BASE + 'board_positions.txt').decode('utf-8-sig')
        result['sustech'] = {'board_sections': len(re.findall(r'(?m)^Board\s+\d+:', boards))}
    return result


class Collector:
    def __init__(self, output, *, max_bytes, max_requests, delay, timeout, transport='urllib'):
        self.root = Path(output).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / 'raw').mkdir(exist_ok=True)
        self.state_path = self.root / 'acquisition.json'
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {
            'schema': 'jungle-supplementary-acquisition-v1', 'resources': {}, 'summaries': {}}
        self.max_bytes, self.max_requests = max_bytes, max_requests
        self.delay, self.timeout = delay, timeout
        self.transport = transport
        self.requests = self.received = 0
        self.last = {}
        self.errors = []
        self.robots = {}
        self.blocked = set()

    def event(self, status, **fields):
        record = {'time_utc': datetime.now(timezone.utc).isoformat(), 'status': status, **fields}
        with (self.root / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
        if status == 'error':
            self.errors.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    def persist(self):
        save_json(self.state_path, self.state)

    def fetch(self, source, url, *, fresh=False, web=False):
        parsed = urlparse(url)
        if parsed.scheme != 'https' or not parsed.hostname:
            raise ValueError('only public HTTPS resource URLs are supported')
        cached = self.state['resources'].get(url)
        if cached and cached['http_status'] == 200 and cached.get('complete') and not fresh:
            path = self.root / cached['path']
            raw = path.read_bytes()
            if len(raw) != cached['bytes'] or digest(raw) != cached['sha256']:
                raise ValueError('cached resource changed: ' + url)
            return raw
        if web and not self.allowed(url):
            raise ValueError('live robots policy could not authorize: ' + url)
        if parsed.hostname in self.blocked:
            raise ValueError('host stopped after access/rate rejection')
        if self.requests >= self.max_requests or self.received >= self.max_bytes:
            raise ValueError('download budget exhausted')
        time.sleep(max(0, self.delay - (time.monotonic() - self.last.get(parsed.hostname, 0))))
        self.last[parsed.hostname] = time.monotonic()
        self.requests += 1
        limit = min(16 * 1024 * 1024, self.max_bytes - self.received)
        if self.transport == 'curl':
            with tempfile.TemporaryDirectory(dir=self.root) as folder:
                body = Path(folder) / 'response.bin'
                result = subprocess.run(['curl', '--silent', '--show-error', '--location',
                    '--proto', '=https', '--proto-redir', '=https', '--max-time', str(self.timeout),
                    '--max-filesize', str(limit), '--user-agent', UA, '--output', str(body),
                    '--write-out', '%{http_code}\n%{url_effective}\n%{content_type}\n', url],
                    capture_output=True, text=True, timeout=self.timeout + 5)
                if result.returncode:
                    raise ValueError('curl transport failed: ' + result.stderr.strip())
                status_text, final, media = result.stdout.splitlines()[:3]
                status = int(status_text)
                with body.open('rb') as stream:
                    raw = stream.read(limit + 1)
        else:
            try:
                response = urlopen(Request(url, headers={'User-Agent': UA, 'Accept-Encoding': 'identity'}), timeout=self.timeout)
            except HTTPError as exc:
                response = exc
            with response:
                status = response.code
                raw = response.read(limit + 1)
                final = response.geturl()
                media = response.headers.get('Content-Type', '')
        self.received += len(raw)
        # Preserve every bounded raw response before parsing, including HTTP errors.
        name = 'raw/' + digest(raw) + ('.json' if 'json' in media else '.bin')
        path = self.root / name
        if not path.exists():
            with path.open('xb') as stream:
                stream.write(raw)
        entry = {'source': source, 'url': url, 'final_url': final, 'path': name, 'sha256': digest(raw),
                 'bytes': len(raw), 'http_status': status, 'content_type': media, 'complete': len(raw) <= limit,
                 'acquired_utc': datetime.now(timezone.utc).isoformat()}
        self.state['resources'][url] = entry
        self.persist()
        self.event('downloaded' if status == 200 else 'http_error', **entry)
        if len(raw) > limit:
            raise ValueError('response exceeded bounded resource size; retained prefix only')
        if urlparse(final).scheme != 'https' or (web and urlparse(final).netloc != parsed.netloc):
            raise ValueError('unexpected redirect')
        if status != 200:
            if status in (401, 403, 429):
                self.blocked.add(parsed.hostname)
            raise ValueError(f'HTTP {status}: {url}')
        return raw

    def allowed(self, url):
        parsed = urlparse(url)
        origin = f'{parsed.scheme}://{parsed.netloc}'
        if origin not in self.robots:
            raw = self.fetch('robots', origin + '/robots.txt', fresh=True)
            parser = RobotFileParser()
            parser.parse(raw.decode('utf-8', errors='replace').splitlines())
            self.robots[origin] = parser
        return self.robots[origin].can_fetch(UA, url)

    def attempt(self, source, callback):
        try:
            return callback()
        except Exception as exc:
            self.event('error', source=source, error=f'{type(exc).__name__}: {exc}')
            return None

    def openml(self):
        metadata = json.loads(self.fetch('openml', 'https://www.openml.org/api/v1/json/data/41027'))['data_set_description']
        if str(metadata['id']) != '41027' or not metadata['name'].startswith('jungle_chess_2pcs_'):
            raise ValueError('unexpected OpenML dataset identity')
        url = metadata.get('url', ARFF).replace('http://', 'https://', 1)
        if urlparse(url).hostname not in ('openml.org', 'www.openml.org', 'api.openml.org'):
            raise ValueError('unexpected OpenML metadata download host')
        raw = self.fetch('openml', url)
        summary = arff_summary(raw, metadata.get('md5_checksum'))
        return {**summary, 'dataset_id': 41027, 'name': metadata['name'], 'licence': metadata.get('licence'),
                'data_url': url, 'data_sha256': digest(raw)}

    def sustech(self):
        data = self.fetch('sustech', BASE + 'board_positions.txt')
        text = data.decode('utf-8-sig')
        if len(text) < 100 or '<html' in text[:500].lower():
            raise ValueError('unexpected board position file')
        xlsx = self.fetch('sustech', BASE + 'Engine%20Testing%20Record.xlsx')
        with zipfile.ZipFile(io.BytesIO(xlsx)) as archive:
            if 'xl/workbook.xml' not in archive.namelist() or archive.testzip():
                raise ValueError('invalid XLSX')
        return {'text_lines': len(text.splitlines()), 'files': 2, 'ready_for_standard_training': False,
                'reason': 'test boards and match statistics; no verified full game history', 'licence': 'not yet verified'}

    def mistboard(self):
        studies = []
        for study, expected in STUDIES.items():
            url = 'https://mistboard.com/study/' + study
            urls = chapters(self.fetch('mistboard', url, web=True), study)
            acquired = []
            for child in urls:
                raw = self.attempt('mistboard-chapter:' + child, lambda child=child: self.fetch('mistboard', child, web=True))
                if raw is not None:
                    acquired.append(child)
            if len(urls) != expected:
                self.event('error', source='mistboard', error=f'{study}: discovered {len(urls)}, expected {expected}')
            studies.append({'study': study, 'expected': expected, 'discovered': len(urls), 'downloaded': len(acquired), 'chapter_urls': acquired})
        return {'studies': studies, 'chapter_pages': sum(x['downloaded'] for x in studies),
                'legal_replay_verified': False, 'ready_for_standard_training': False, 'licence': 'not yet verified'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='artifacts/data/jungle-extra-data')
    parser.add_argument('--sources', default='openml,sustech,mistboard')
    parser.add_argument('--max-bytes', type=int, default=64 * 1024 * 1024)
    parser.add_argument('--max-requests', type=int, default=80)
    parser.add_argument('--delay', type=float, default=3)
    parser.add_argument('--timeout', type=float, default=30)
    parser.add_argument('--transport', choices=('urllib', 'curl'), default='urllib')
    parser.add_argument('--verify', action='store_true', help='Offline byte/notation verification; no downloads')
    args = parser.parse_args(argv)
    if args.verify:
        result = verify_acquisition(args.output)
        save_json(Path(args.output) / 'verification.json', result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.max_bytes <= 0 or args.max_requests <= 0 or args.delay < 1 or args.timeout <= 0:
        parser.error('budgets/timeout must be positive, delay >=1')
    sources = args.sources.split(',')
    if not sources or set(sources) - {'openml', 'mistboard', 'sustech'}:
        parser.error('sources must be openml,mistboard,sustech')
    collector = Collector(args.output, max_bytes=args.max_bytes, max_requests=args.max_requests, delay=args.delay, timeout=args.timeout, transport=args.transport)
    # One process per output; stale lock requires explicit operator review.
    lock = collector.root / 'download.lock'
    with lock.open('x') as stream:
        stream.write(str(__import__('os').getpid()) + '\n')
    try:
        for source in sources:
            value = collector.attempt(source, getattr(collector, source))
            if value is not None:
                collector.state['summaries'][source] = value
                collector.persist()
        result = {'schema': 'jungle-supplementary-run-v1', 'network_requests': collector.requests,
                  'downloaded_bytes': collector.received, 'errors': collector.errors,
                  'summaries': collector.state['summaries'], 'training_performed': False}
        save_json(collector.root / 'last-run.json', result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if collector.errors else 0
    finally:
        lock.unlink()


if __name__ == '__main__':
    raise SystemExit(main())
