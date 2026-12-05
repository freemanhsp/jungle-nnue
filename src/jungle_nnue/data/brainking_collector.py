#!/usr/bin/env python3
"""BrainKing Jungle research collector. Python 3.9+, standard library only.
Discover on permitted public index pages; import local HTML; download archive
pages only if permitted by robots.txt or explicitly authorized by site owner.
No login, ID enumeration, proxy rotation, or evasion of HTTP restrictions.
"""
from __future__ import annotations
import argparse
import datetime as dt
import errno
import hashlib
import http.client
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
import socket
import sqlite3
import ssl
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.robotparser import RobotFileParser

VERSION = '1.2.0'
BASE = 'https://brainking.com'
UA = 'JungleChessAcademicCollector/1.0'
SEED = BASE + '/en/Tournaments?tri=22041'
ARCHIVE = BASE + '/en/ArchivedGame?g='
MOVE = re.compile(r'(?<![A-Za-z0-9])([a-g][1-9])\s*([-x×])\s*([a-g][1-9])(?![A-Za-z0-9])', re.I)


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def atomic(p, data):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.part'); tmp.write_bytes(data); tmp.replace(p)


def write_json(p, obj):
    atomic(p, (json.dumps(obj, ensure_ascii=False, indent=2) + '\n').encode())


class Page(HTMLParser):
    def __init__(self, source):
        super().__init__(convert_charrefs=True)
        self.links = []; self.parts = []; self.skip = 0; self.feed(source)
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ('script','style'): self.skip += 1
        if self.skip: return
        if tag == 'a' and a.get('href'): self.links.append(a['href'])
        if tag in ('p','br','td','tr','li','h1','h2','div'): self.parts.append(' ')
    def handle_endtag(self, tag):
        if tag in ('script','style'): self.skip = max(0,self.skip-1)
        elif not self.skip and tag in ('p','td','tr','li','h1','h2','div'): self.parts.append(' ')
    def handle_data(self, data):
        if not self.skip: self.parts.append(data)
    @property
    def text(self): return re.sub(r'\s+', ' ', ''.join(self.parts)).strip()


def decode(data):
    return data.decode('utf-8-sig', errors='replace')


def parse_game(data, expected_id=None):
    t = Page(decode(data)).text
    if not re.search(r'\bJungle\s*\(', t) or re.search(r'\bBig Jungle\s*\(', t):
        raise ValueError('Not an identified standard Jungle (7x9) record')
    gid = re.search(r'Game ID:\s*(\d+)',t,re.I)
    marker = re.search(r'Game notation',t,re.I)
    if not gid or not marker or marker.start()<gid.end():
        raise ValueError('Missing ID or notation; possibly private game or incomplete page')
    gid = gid[1]
    if expected_id is not None and gid != str(expected_id): raise ValueError('Game ID mismatch')
    section = re.split(r'Copyright\s*©|Back to the top',t[marker.end():],maxsplit=1,flags=re.I)[0]
    moves = [a.lower()+b.lower() for a,_,b in MOVE.findall(section)]
    if not moves: raise ValueError('No recognizable coordinate moves')
    if any(m[:2]==m[2:] for m in moves): raise ValueError('Null move in notation')
    # Confirm contiguous full-move numbering and exactly 1-2 plies per numbered row.
    numbered = list(re.finditer(r'(?<![\w:])(\d+)\.\s+(?=[a-g][1-9]\s*[-x×])',section,re.I))
    if not numbered or [int(n[1]) for n in numbered]!=list(range(1,len(numbered)+1)):
        raise ValueError('Missing/non-contiguous move numbers')
    for i,n in enumerate(numbered):
        end=numbered[i+1].start() if i+1<len(numbered) else len(section)
        count=len(MOVE.findall(section[n.end():end]))
        if count!=2 and not (i==len(numbered)-1 and count==1): raise ValueError('Unexpected plies in numbered row')
    if len(moves) not in (2*len(numbered)-1,2*len(numbered)):
        raise ValueError('Notation length mismatch')
    header=t[t.find('Game ID:'):marker.start()]
    if re.search(r'\bPrivate game\b',header,re.I):raise ValueError('Private game excluded')
    reason=None
    for pat,name in [(r'timed out','timeout'),(r'resigned','resignation'),(r'entered opponent.?s lair','den_entry'),(r'drawn|draw game','draw_unverified')]:
        if re.search(pat,header,re.I): reason=name;break
    return {'schema':'candidate_game_v1','source':'brainking','source_game_id':gid,
            'source_url':ARCHIVE+gid,'moves':moves,'move_encoding':'from_to_coordinates_a1_g9',
            'plies':len(moves),'source_termination_hint':reason,'raw_sha256':sha(data),
            'source_initial_state':'unverified_source_start','legal_replay_verified':False,
            'label_status':'unlabeled_candidate','source_rules_note':'Verify BrainKing rules, coordinate orientation and complete history before target-rule replay.'}


def index_url(raw):
    """Allow only explicit standard-Jungle tournament/filtered finished-game indexes."""
    p=urlsplit(raw); q=parse_qs(p.query,keep_blank_values=True)
    if p.scheme!='https' or p.netloc!='brainking.com' or p.fragment or any(len(v)!=1 for v in q.values()):
        raise ValueError('Use an HTTPS brainking.com URL without fragments')
    if p.path=='/en/Tournaments' and 'tri' in q and q['tri'][0].isdigit():
        allowed={'tri','bms','p'}
    elif p.path=='/en/Profile' and q.get('tp')==['56'] and 'u' in q and q['u'][0].isdigit() and q.get('p')==['1']:
        allowed={'tp','u','p','bms','bgs','bms2','dy'}
    else:
        raise ValueError('Only explicit Jungle tournament tri= or Profile?p=1&tp=56&u= indexes are accepted')
    if not set(q)<=allowed or any(not v[0].isdigit() for v in q.values()):
        raise ValueError('Unexpected index query fields')
    return BASE+p.path+'?'+urlencode(sorted((k,v[0]) for k,v in q.items()))


def parse_index(data, url):
    p=Page(decode(data)); u=urlsplit(url)
    # Tournament title must identify Jungle (not Big Jungle). Filtered profile uses tp=56;
    # all discovered game IDs are leads and will still be checked at archive parsing.
    if u.path=='/en/Tournaments' and not re.search(r'\(Jungle\s*-\s*show rules\)',p.text,re.I):
        raise ValueError('Could not verify Jungle tournament heading')
    if u.path=='/en/Profile' and not re.search(r'Finished games',p.text,re.I):
        raise ValueError('Could not verify finished games index')
    ids=set(); more=set()
    for link in p.links:
        absolute=urljoin(url,link); a=urlsplit(absolute); q=parse_qs(a.query)
        if a.scheme=='https' and a.netloc=='brainking.com' and a.path=='/en/ArchivedGame' and len(q.get('g',[]))==1 and q['g'][0].isdigit():
            ids.add(q['g'][0])
        # Only follow links within exactly the same tournament or filtered profile.
        try:
            candidate=index_url(absolute); cq=parse_qs(urlsplit(candidate).query); original=parse_qs(u.query)
            scope=('tri',) if u.path=='/en/Tournaments' else ('u','tp','p')
            if urlsplit(candidate).path==u.path and all(cq.get(k)==original.get(k) for k in scope) and candidate!=url:
                more.add(candidate)
        except ValueError: pass
    return sorted(ids,key=int), sorted(more)


class StopRun(Exception): pass


class TransientNetworkExhausted(StopRun):
    def __init__(self,url,kind,message):
        super().__init__(message)
        self.url=url
        self.kind=kind


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None


def network_error_kind(exc):
    # urllib may wrap the underlying SSL/socket exception in URLError.reason.
    reason = exc.reason if isinstance(exc, URLError) else exc
    if isinstance(reason, ssl.SSLCertVerificationError):
        return 'certificate_verification', False
    if isinstance(reason, ssl.SSLEOFError):
        return 'tls_unexpected_eof', True
    if isinstance(reason, ssl.SSLError):
        if getattr(reason, 'reason', '') == 'UNEXPECTED_EOF_WHILE_READING':
            return 'tls_unexpected_eof', True
        return 'tls_other', False
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return 'timeout', True
    if isinstance(reason, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError,
                           http.client.RemoteDisconnected, http.client.IncompleteRead)):
        return 'connection_interrupted', True
    if isinstance(reason, socket.gaierror):
        return 'dns_temporary' if reason.errno == socket.EAI_AGAIN else 'dns_error', reason.errno == socket.EAI_AGAIN
    if isinstance(reason, OSError) and reason.errno in (errno.ECONNRESET, errno.ECONNABORTED, errno.ETIMEDOUT, errno.EPIPE):
        return 'connection_interrupted', True
    return 'other_network_error', False


class Client:
    def __init__(self,args,root,grant=None):
        self.a=args;self.root=root;self.grant=grant;self.count=0;self.last_start=None
        self.delay=max(args.delay,float(grant['minimum_interval_seconds']) if grant else 0)
        self.budget=min(args.max_requests,int(grant['max_requests_per_run'])) if grant else args.max_requests
        self.opener=build_opener(NoRedirect());self.robot=None
        self.log=root/'events.jsonl'
    def event(self,**obj):
        with self.log.open('a',encoding='utf-8') as f: f.write(json.dumps({'time_utc':utc(),**obj},ensure_ascii=False)+'\n')
    def raw(self,url,limit=2*1024*1024):
        u=urlsplit(url)
        if u.scheme!='https' or u.netloc!='brainking.com':raise StopRun('Unexpected host or scheme')
        retries=getattr(self.a,'network_retries',2)
        backoff=getattr(self.a,'retry_backoff',60.0)
        for attempt in range(retries+1):
            if self.count>=self.budget:raise StopRun('Request budget exhausted; rerun to resume')
            if self.last_start is not None: time.sleep(max(0,self.delay-(time.monotonic()-self.last_start)))
            self.last_start=time.monotonic();self.count+=1
            self.event(status='request_start',url=url,request_number=self.count,effective_minimum_interval_seconds=self.delay,attempt=attempt+1)
            try:
                # TLS checks remain enabled, including the user's SSL_CERT_FILE.
                with self.opener.open(Request(url,headers={'User-Agent':UA,'Accept-Encoding':'identity'}),timeout=self.a.timeout) as r:
                    data=r.read(limit+1)
                    if len(data)>limit: raise StopRun('Response too large')
                    self.event(status='http_ok',url=url,http_status=r.status,bytes=len(data),sha256=sha(data),request_number=self.count,attempt=attempt+1)
                    return data
            except HTTPError as e:
                # Never retry explicit refusals, rate limits, redirects or server errors.
                self.event(status='http_error',url=url,http_status=e.code,retry_after=e.headers.get('Retry-After'),request_number=self.count)
                if e.code in (401,403,429) or e.code>=500 or 300<=e.code<400:
                    raise StopRun(f'HTTP {e.code}; stop immediately (Retry-After={e.headers.get("Retry-After")})') from e
                raise
            except (URLError,TimeoutError,OSError,http.client.HTTPException) as e:
                kind,transient=network_error_kind(e)
                self.event(status='network_error',url=url,error=str(e),error_kind=kind,transient=transient,request_number=self.count,attempt=attempt+1)
                if not transient:
                    raise StopRun(f'Network error ({kind}); stop: {e}') from e
                if self.count>=self.budget:
                    raise StopRun(f'Temporary network error ({kind}); request budget reached; current task remains pending: {e}') from e
                if attempt>=retries:
                    raise TransientNetworkExhausted(url,kind,f'Temporary network error ({kind}); retry limit reached: {e}') from e
                wait=max(self.delay,backoff*(2**attempt))
                self.event(status='network_retry_scheduled',url=url,error_kind=kind,wait_seconds=wait,next_attempt=attempt+2,remaining_request_budget=self.budget-self.count)
                print(f'[network-retry] {kind}: {e}; wait {wait:g}s, retry {attempt+1}/{retries} ({url})',file=sys.stderr,flush=True)
                time.sleep(wait)
        raise StopRun('Unexpected retry state')
    def check_robots(self):
        if self.robot is not None:return
        try: b=self.raw(BASE+'/robots.txt',1024*1024)
        except HTTPError as e: raise StopRun(f'Cannot establish robots policy: HTTP {e.code}') from e
        # Reject an HTML error page masquerading as policy.
        if '<html' in decode(b)[:300].lower() or not re.search(r'^\s*User-agent:',decode(b),re.I|re.M):
            raise StopRun('Unexpected robots response; verify policy manually')
        atomic(self.root/'raw'/'robots.txt',b)
        self.robot=RobotFileParser(BASE+'/robots.txt');self.robot.parse(decode(b).splitlines())
        self.event(status='robots_verified',sha256=sha(b))
        crawl_delay=self.robot.crawl_delay(UA)
        if crawl_delay is not None:self.delay=max(self.delay,crawl_delay)
    def fetch(self,url,archive=False):
        self.check_robots()
        if self.robot.can_fetch(UA,url):return self.raw(url)
        if archive and self.grant and url.startswith(ARCHIVE) and ('allowed_game_ids' not in self.grant or url[len(ARCHIVE):] in self.grant['allowed_game_ids']):
            self.event(status='owner_authorization_used',url=url,permission_reference=self.grant['permission_reference'],grant_sha256=self.grant['_sha256'])
            return self.raw(url)
        self.event(status='robots_disallowed',url=url);raise StopRun('robots.txt disallows this URL; no request sent')


def grant_file(path):
    if not path:return None
    b=Path(path).read_bytes(); r=json.loads(b)
    required={'granted_by','permission_reference','expires_on','allowed_path','minimum_interval_seconds','max_requests_per_run','permission_confirmed'}
    if not isinstance(r,dict) or not required<=r.keys() or r['permission_confirmed'] is not True or r['allowed_path']!='/en/ArchivedGame' or not str(r['granted_by']).strip() or not str(r['permission_reference']).strip():
        raise ValueError('Authorization record must document actual site-owner permission for /en/ArchivedGame')
    if dt.date.fromisoformat(r['expires_on'])<dt.datetime.now(dt.timezone.utc).date():raise ValueError('Authorization expired')
    if not math.isfinite(float(r['minimum_interval_seconds'])) or not 10<=float(r['minimum_interval_seconds']) or not 1<=int(r['max_requests_per_run'])<=1000:raise ValueError('Invalid authorized limits (at least 10s / at most 1000 requests per run)')
    if 'allowed_game_ids' in r:
        if not isinstance(r['allowed_game_ids'],list) or any(not str(g).isdigit() for g in r['allowed_game_ids']):
            raise ValueError('Invalid allowed_game_ids')
        r['allowed_game_ids']=[str(g) for g in r['allowed_game_ids']]
    r['_sha256']=sha(b);return r


class Store:
    def __init__(self,root):
        self.root=root;root.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(root/'collector.sqlite3',timeout=10)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript('''CREATE TABLE IF NOT EXISTS indexes(url TEXT PRIMARY KEY,status TEXT NOT NULL DEFAULT 'pending',error TEXT,raw_path TEXT);
        CREATE TABLE IF NOT EXISTS games(id TEXT PRIMARY KEY,status TEXT NOT NULL DEFAULT 'pending',error TEXT,raw_path TEXT,raw_sha256 TEXT,plies INTEGER);
        CREATE TABLE IF NOT EXISTS provenance(game_id TEXT,index_url TEXT,PRIMARY KEY(game_id,index_url));''')
    def seed(self,url):
        self.db.execute('INSERT OR IGNORE INTO indexes(url) VALUES (?)',(url,));self.db.commit()
    def index_done(self,url,ids,more,rel):
        with self.db:
            self.db.execute("UPDATE indexes SET status='done',error=NULL,raw_path=? WHERE url=?",(rel,url))
            for gid in ids:
                self.db.execute('INSERT OR IGNORE INTO games(id) VALUES (?)',(gid,));self.db.execute('INSERT OR IGNORE INTO provenance VALUES (?,?)',(gid,url))
            for x in more:self.db.execute('INSERT OR IGNORE INTO indexes(url) VALUES (?)',(x,))
    def defer_index(self,url,reason):
        with self.db:
            row=self.db.execute('SELECT status FROM indexes WHERE url=?',(url,)).fetchone()
            if not row or row[0] not in ('pending','failed','deferred'):
                raise ValueError('Only an existing pending/failed/deferred index can be deferred; completed or unknown index unchanged')
            self.db.execute("UPDATE indexes SET status='deferred',error=? WHERE url=?",(str(reason)[:1000],url))
    def requeue_index(self,url):
        with self.db:
            row=self.db.execute('SELECT status FROM indexes WHERE url=?',(url,)).fetchone()
            if not row or row[0]!='deferred':
                raise ValueError('Only an existing deferred index can be requeued')
            self.db.execute("UPDATE indexes SET status='pending',error=NULL WHERE url=?",(url,))
    def fail(self,table,key,error):
        col='url' if table=='indexes' else 'id'
        with self.db:self.db.execute(f"UPDATE {table} SET status='failed',error=? WHERE {col}=?",(str(error)[:1000],key))
    def save_game(self,r,data,local=False):
        gid=r['source_game_id'];digest=r['raw_sha256'];rel='raw/games/'+gid+'_'+digest[:12]+'.html'
        existing=self.db.execute('SELECT raw_sha256 FROM games WHERE id=? AND status=\'done\'',(gid,)).fetchone()
        if existing:
            if existing[0]!=digest:print(f'[duplicate] {gid}: existing accepted record unchanged');return
            return
        atomic(self.root/rel,data);r['raw_path']=rel;r['acquisition']='local_import' if local else 'online_authorized_or_robots_allowed'
        write_json(self.root/'candidates'/(gid+'.json'),r)
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO games(id) VALUES (?)',(gid,))
            self.db.execute("UPDATE games SET status='done',error=NULL,raw_path=?,raw_sha256=?,plies=? WHERE id=?",(rel,digest,r['plies'],gid))
    def export(self):
        records=[]
        for gid,rawhash in self.db.execute("SELECT id,raw_sha256 FROM games WHERE status='done' ORDER BY CAST(id AS INTEGER)"):
            p=self.root/'candidates'/(gid+'.json');r=json.loads(p.read_text(encoding='utf-8'))
            if r['raw_sha256']!=rawhash:raise ValueError('Candidate hash mismatch: '+gid)
            records.append(r)
        atomic(self.root/'candidate_games.jsonl',b''.join((json.dumps(r,ensure_ascii=False)+'\n').encode() for r in records))
        atomic(self.root/'game_ids.txt',(''.join(r[0]+'\n' for r in self.db.execute('SELECT id FROM games ORDER BY CAST(id AS INTEGER)'))).encode())
        deferred=[{'url':u,'reason':e} for u,e in self.db.execute("SELECT url,error FROM indexes WHERE status='deferred' ORDER BY rowid")]
        atomic(self.root/'deferred_indexes.jsonl',b''.join((json.dumps(row,ensure_ascii=False)+'\n').encode() for row in deferred))
        obj={'indexes':dict(self.db.execute('SELECT status,count(*) FROM indexes GROUP BY status')),'games':dict(self.db.execute('SELECT status,count(*) FROM games GROUP BY status')),'candidate_games':len(records),'candidate_plies':sum(r['plies'] for r in records),'unlabeled':True}
        write_json(self.root/'summary.json',obj);return obj


def discover(a,s,c):
    seeds=list(a.index_url or [])
    if a.index_file:seeds+= [x.strip() for x in Path(a.index_file).read_text(encoding='utf-8-sig').splitlines() if x.strip() and not x.lstrip().startswith('#')]
    for url in seeds or [SEED]:s.seed(index_url(url))
    if a.follow_pagination:
        # Previously completed index pages can contribute their visible year/page links
        # without repeating their HTTP requests.
        for url,rel in s.db.execute("SELECT url,raw_path FROM indexes WHERE status='done'").fetchall():
            if rel and (s.root/rel).is_file():
                try:
                    ids,more=parse_index((s.root/rel).read_bytes(),url)
                    s.index_done(url,ids,more,rel)
                except ValueError as e:print(f'[cached index warning] {url}: {e}',file=sys.stderr)
    if a.retry_failed:
        with s.db:s.db.execute("UPDATE indexes SET status='pending' WHERE status='failed'")
    deferred_this_run=0
    for _ in range(a.limit):
        row=s.db.execute("SELECT url FROM indexes WHERE status='pending' ORDER BY rowid LIMIT 1").fetchone()
        if not row:break
        url=row[0];rel='raw/indexes/'+sha(url.encode())[:20]+'.html'
        try:
            p=s.root/rel;data=p.read_bytes() if p.exists() else c.fetch(url)
            ids,more=parse_index(data,url);atomic(p,data);s.index_done(url,ids,more if a.follow_pagination else [],rel)
            print(f'[index] {url}: {len(ids)} game IDs; {len(more)} pagination leads',flush=True)
        except TransientNetworkExhausted as e:
            # Do not treat failure to get robots.txt, budget exhaustion, explicit
            # HTTP limits, certificate failures, etc. as one bad index page.
            if not getattr(a,'defer_index_on_network_error',False) or e.url!=url or c.robot is None or e.kind not in ('tls_unexpected_eof','connection_interrupted','timeout'):
                raise
            s.defer_index(url,str(e));deferred_this_run+=1
            c.event(status='index_deferred',url=url,error_kind=e.kind,error=str(e))
            print(f'[deferred] {url}: {e}; no automatic retry of this page in the current run',file=sys.stderr,flush=True)
            if deferred_this_run>=2:
                raise StopRun('Two distinct index pages exhausted network retries; stop to avoid stressing the server') from e
            if c.count>=c.budget or _+1>=a.limit or not s.db.execute("SELECT 1 FROM indexes WHERE status='pending' LIMIT 1").fetchone():
                raise StopRun('Deferred index saved; no remaining budget or pending indexes') from e
            # Give the server a substantial rest before the next allowed index.
            # No host/user-agent/IP changes, no retry of deferred URLs.
            wait=max(c.delay,getattr(a,'index_cooldown',300.0))
            c.event(status='index_cooldown',url=url,wait_seconds=wait)
            print(f'[cooldown] wait {wait:g}s before one next permitted index; a second exhausted page stops the run',file=sys.stderr,flush=True)
            time.sleep(wait)
        except StopRun:raise
        except Exception as e:s.fail('indexes',url,e);print(f'[failed] {url}: {e}',file=sys.stderr)


def download(a,s,c):
    if a.retry_failed:
        with s.db:s.db.execute("UPDATE games SET status='pending' WHERE status='failed'")
    rows=s.db.execute("SELECT id FROM games WHERE status='pending' ORDER BY CAST(id AS INTEGER)").fetchall()
    if c.grant and 'allowed_game_ids' in c.grant:
        permitted=set(c.grant['allowed_game_ids']);rows=[r for r in rows if r[0] in permitted]
    rows=rows[:a.limit]
    if a.dry_run:
        print('Pending IDs (no network):',*[r[0] for r in rows]);return
    if not rows:return
    # Check policy before any actual historical record request.
    c.check_robots()
    if not c.robot.can_fetch(UA,ARCHIVE+rows[0][0]) and not c.grant:raise StopRun('Archive excluded by robots.txt. Obtain site-owner authorization or import lawfully saved local HTML.')
    for (gid,) in rows:
        try:
            b=c.fetch(ARCHIVE+gid,archive=True);r=parse_game(b,gid);s.save_game(r,b)
            print(f'[game] {gid}: {r["plies"]} plies',flush=True)
        except StopRun:raise
        except Exception as e:
            s.fail('games',gid,e);print(f'[failed] {gid}: {e}',file=sys.stderr)


def import_local(a,s):
    src=Path(a.directory).resolve()
    if not src.is_dir():raise ValueError('Local directory not found')
    for p in sorted(src.rglob('*')):
        if p.is_file() and p.suffix.lower() in ('.html','.htm'):
            try:
                b=p.read_bytes();r=parse_game(b);s.save_game(r,b,True);print(f'[local] {r["source_game_id"]}: {r["plies"]} plies')
            except Exception as e:
                print(f'[failed] {p.name}: {e}',file=sys.stderr)
                with (s.root/'events.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps({'time_utc':utc(),'status':'local_parse_failed','file':p.name,'error':str(e)},ensure_ascii=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='brainking-data');p.add_argument('--delay',type=float,default=10);p.add_argument('--timeout',type=float,default=30);p.add_argument('--max-requests',type=int,default=20);p.add_argument('--version',action='version',version=VERSION)
    p.add_argument('--network-retries',type=int,default=2,help='Retries per URL for selected transient network failures only (0..3; default 2)')
    p.add_argument('--retry-backoff',type=float,default=60,help='Initial retry wait in seconds, doubled after each retry (>=60; default 60)')
    sub=p.add_subparsers(dest='cmd',required=True)
    d=sub.add_parser('discover');d.add_argument('--index-url',action='append');d.add_argument('--index-file');d.add_argument('--follow-pagination',action='store_true');d.add_argument('--limit',type=int,default=10);d.add_argument('--retry-failed',action='store_true')
    d.add_argument('--defer-index-on-network-error',action='store_true',help='After exhausted transient retries on one index, defer it and cool down before continuing; stop after two exhausted index pages in the run')
    d.add_argument('--index-cooldown',type=float,default=300,help='Wait after deferring an index (>=300 seconds)')
    d=sub.add_parser('defer-index',help='Offline: defer one existing index without requesting it');d.add_argument('--index-url',required=True);d.add_argument('--reason',default='Manual deferral after repeated connection failures')
    d=sub.add_parser('requeue-index',help='Offline: return one deferred index to pending after manual review');d.add_argument('--index-url',required=True)
    d=sub.add_parser('download');d.add_argument('--authorization-file');d.add_argument('--limit',type=int,default=10);d.add_argument('--dry-run',action='store_true');d.add_argument('--retry-failed',action='store_true')
    d=sub.add_parser('import-local');d.add_argument('directory');sub.add_parser('status')
    a=p.parse_args()
    if not math.isfinite(a.delay) or not math.isfinite(a.timeout) or not math.isfinite(a.retry_backoff) or not 10<=a.delay or not 1<=a.max_requests<=1000 or a.timeout<=0 or getattr(a,'limit',1)<1 or not 0<=a.network_retries<=3 or a.retry_backoff<60 or not math.isfinite(getattr(a,'index_cooldown',300)) or getattr(a,'index_cooldown',300)<300:p.error('Require delay >=10s, request budget 1..1000, positive timeout/limit, retries 0..3, retry-backoff >=60s, index-cooldown >=300s')
    root=Path(a.output).expanduser().resolve();root.mkdir(parents=True,exist_ok=True)
    # One process per output directory. Never use concurrent collectors to evade pacing.
    lock=root/'.collector.lock'
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except FileExistsError:
        print('[stopped] Output is locked. Check whether the prior process is alive before removing a stale lock.',file=sys.stderr);return 2
    try:
        with os.fdopen(fd,'w') as f:f.write(f'pid={os.getpid()}\ncreated_utc={utc()}\n')
        s=Store(root);code=0
        try:
            if a.cmd=='discover':discover(a,s,Client(a,root))
            elif a.cmd=='download':download(a,s,Client(a,root,grant_file(a.authorization_file)))
            elif a.cmd=='import-local':import_local(a,s)
            elif a.cmd=='defer-index':
                url=index_url(a.index_url);s.defer_index(url,a.reason);print(f'[deferred offline] {url}',flush=True)
            elif a.cmd=='requeue-index':
                url=index_url(a.index_url);s.requeue_index(url);print(f'[requeued offline] {url}',flush=True)
        except (StopRun,KeyboardInterrupt,ValueError,OSError) as e:
            print('[stopped]',str(e) or 'interrupted; safe to resume',file=sys.stderr);code=2
        finally:
            try:print(json.dumps(s.export(),ensure_ascii=False,indent=2))
            finally:s.db.close()
        return code
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':sys.exit(main())
