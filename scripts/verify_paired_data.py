#!/usr/bin/env python3
"""Recompute saved graph isolation and label/fingerprint checks without NPZ rereads."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jungle_nnue.data.development import sha256_file


def verify(folder):
    report = json.loads((folder / 'manifest.json').read_text())
    graph_file = folder / report['graph_anchors']['path']
    assert sha256_file(graph_file) == report['graph_anchors']['sha256']
    with gzip.open(graph_file, 'rt') as stream: graph = json.load(stream)
    # Independent union implementation over a bipartite game/board graph.
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x: parent[x] = find(parent[x])
        return parent[x]
    for game, board in graph['edges']:
        a, b = find('g:' + game), find('b:' + board)
        if a != b: parent[b] = a
    games = defaultdict(list)
    for game, _ in graph['edges']: games[find('g:' + game)].append(game)
    canonical = {root: min(values) for root, values in games.items()}
    historical = {find('g:' + g) for g in graph['historical_games']}
    nontrain = {find('g:' + g) for g in graph['nontraining_games']}
    split_groups, fingerprints = {}, {}
    total_rows, max_norm_error = 0, 0
    for split, stats in report['splits'].items():
        path = folder / stats['path']
        assert path.stat().st_size == stats['bytes'] and sha256_file(path) == stats['sha256']
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == stats['rows']
        ids = [(r['source']['sha256'], r['source']['row_zero_based']) for r in rows]
        assert ids == sorted(ids) and len(set(ids)) == len(ids)
        seen = set(); h = hashlib.sha256()
        for r in rows:
            root = find('g:' + r['source']['game_hash'])
            assert r['group_id'] == canonical[root]
            seen.add(root)
            if split == 'train': assert root not in nontrain
            if split == 'e': assert root not in historical
            b = r['board']; mirror = [b[y*7+6-x] for y in range(9) for x in range(7)]
            board = hashlib.sha256(b'0:draw:none:' + min(bytes(p+8 for p in b), bytes(p+8 for p in mirror))).hexdigest()
            assert find('b:' + board) == root
            assert r['target_wld'] in ([1,0,0],[0,1,0],[0,0,1])
            assert r['weight'] > 0 and math.isfinite(r['weight'])
            assert not any(r['history']) and not r['metadata']['initial_hint_row']
            raw, soft = r['source_search_wld'], r['search_wld']
            assert all(0<=p<=1 and math.isfinite(p) for p in raw)
            assert abs(sum(raw)-1) <= 1e-5
            error = max(abs(p / sum(raw) - q) for p,q in zip(raw,soft))
            max_norm_error = max(max_norm_error, error)
            assert error <= 1e-15 and len(soft) == 3
            value = {k:r[k] for k in ('schema','board','common_globals','history','rules','target_wld','weight','source','group_id')}
            h.update(json.dumps(value,sort_keys=True,separators=(',',':')).encode()); h.update(b'\n')
        assert len(seen) == stats['groups']
        split_groups[split] = seen; fingerprints[split] = h.hexdigest()
        total_rows += len(rows)
        if split != 'e': assert h.hexdigest() == report['fingerprints'][split]['paired']
    assert not any(split_groups[a] & split_groups[b] for a,b in (('train','dev'),('train','e'),('dev','e')))
    for split in ('train','dev'):
        cfg = report['protocol']; original = ROOT / cfg['development_dataset'] / ('medium.jsonl' if split=='train' else 'dev.jsonl')
        h=hashlib.sha256()
        for line in original.read_text().splitlines():
            r=json.loads(line); value={k:r[k] for k in ('schema','board','common_globals','history','rules','target_wld','weight','source','group_id')}
            h.update(json.dumps(value,sort_keys=True,separators=(',',':')).encode()); h.update(b'\n')
        assert h.hexdigest() == report['fingerprints'][split]['original']
    result={'passed':True,'dataset_manifest_sha256':sha256_file(folder/'manifest.json'),
            'verified_rows':total_rows,'graph_edges':len(graph['edges']),
            'numeric_normalization_max_error':max_norm_error,'npz_reread':False,'model_inference':False,
            'e_quality_analysis':False,'split_groups':{k:len(v) for k,v in split_groups.items()}}
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=ROOT/'artifacts/data/paired-supervision-v1/prepared')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); result=verify(args.dataset)
    args.output.write_text(json.dumps(result,indent=2)+'\n'); print(result)
