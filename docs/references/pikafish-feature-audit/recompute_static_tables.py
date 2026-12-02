"""Offline static source audit helper. Run from the main repository root.

Only reads the pinned Pikafish snapshot and prints evidence JSON.
It does not implement the Jungle feature encoder or run any model.
"""

from pathlib import Path
import re,json,hashlib
src=Path('reference-sources/pikafish/src/nnue/features/full_threats.cpp').read_text()
block=src.split('constexpr bool ValidPairs')[1].split('// clang-format on')[0]
rows=re.findall(r'\{\s*([01][01,\s]+)\}',block)
vp=[[int(n) for n in r.split(',') if n.strip()] for r in rows]
assert len(vp)==16 and all(len(r)==16 for r in vp)
pcs=list(range(1,8))+list(range(9,16))
def valid(pc):
    k=pc%8;other=pc>=8
    if k in (1,3,5):return set(range(90))
    if k==2:
        squares={(3,0),(5,0),(4,1),(3,2),(5,2)}
    elif k==6:
        squares={(2,0),(6,0),(0,2),(4,2),(8,2),(2,4),(6,4)}
    elif k==7:
        squares={(x,y) for x in (3,4,5) for y in (0,1,2)}
        if not other:squares={p for p in squares if p[0]!=5}
    elif k==4:
        squares={(x,y) for x in range(9) for y in range(5,10)}|{(x,y) for x in (0,2,4,6,8) for y in (3,4)}
    if other:squares={(x,9-y) for x,y in squares}
    return {y*9+x for x,y in squares}
v={p:valid(p) for p in pcs}
def attacks(pc,s):
    k=pc%8;x,y=s%9,s//9
    if k in (1,3):
        return {t for t in range(90) if t!=s and (t%9==x or t//9==y) and (k!=3 or abs(t%9-x)+abs(t//9-y)>=2)}
    if k==4:
        steps=[(0,1 if pc<8 else -1)]
        if (pc<8 and y>4) or (pc>=8 and y<5):steps.extend([(-1,0),(1,0)])
    elif k==5:steps=[(dx,dy) for dx,dy in ((1,2),(2,1),(-1,2),(-2,1),(1,-2),(2,-1),(-1,-2),(-2,-1))]
    elif k==6:steps=[(dx,dy) for dx in (-2,2) for dy in (-2,2)]
    elif k==2:steps=[(dx,dy) for dx in (-1,1) for dy in (-1,1)]
    else:steps=[(-1,0),(1,0),(0,-1),(0,1)]
    out={9*(y+dy)+x+dx for dx,dy in steps if 0<=x+dx<9 and 0<=y+dy<10}
    if k==6:out={t for t in out if (t//9>4)==(y>4)}
    if k in (2,7):out={t for t in out if 3<=t%9<=5 and (t//9<=2 or t//9>=7)}
    return out
keys=[];counts={str(pc):0 for pc in pcs};same=enemy=0
for pc in pcs:
    for s in sorted(v[pc]):
        targets=attacks(pc,s)
        for q in pcs:
            if not vp[pc][q]:continue
            for t in sorted(targets & v[q]):
                opposing=(pc>=8)!=(q>=8)
                semi=(pc%8==q%8 and pc%8!=5 and (pc%8!=4 or (opposing and s%9==t%9) or (not opposing and s//9==t//9)))
                if semi and s<=t:continue
                keys.append((pc,s,t,q));counts[str(pc)]+=1
                if opposing:enemy+=1
                else:same+=1

assert sum(map(len,v.values()))==689
assert len(keys)==45547
labels=['R','A','C','P','N','B','K','r','a','c','p','n','b','k']
offset=0; psq=[]
for pc,label in zip(pcs,labels):
    psq.append({'piece':label,'piece_code':pc,'count':len(v[pc]),'offset':offset,'squares':sorted(v[pc])})
    offset+=len(v[pc])
bucket_rows=[]
for ur in range(3):
    for vr in range(3):
        for un in range(5):
            for vn in range(5):
                if ur==vr:raw_bucket=ur*8+int(un==vn)*4+min((un+vn)//2,3)
                elif ur==2 and vr==1:raw_bucket=24+int(un+vn>=4)
                elif ur==1 and vr==2:raw_bucket=26+int(un+vn>=4)
                elif ur>0 and vr==0:raw_bucket=28+int(un+vn>=4)
                else:raw_bucket=30+int(un+vn>=4)
                bucket_rows.append([ur,vr,un,vn,raw_bucket])
source_root=Path('reference-sources/pikafish')
provenance=json.loads((source_root/'.reference-provenance.json').read_text())
audit_files=sorted(str(p.relative_to(source_root)) for p in (source_root/'src/nnue').rglob('*') if p.is_file())
audit_files+=['src/types.h','src/misc.h','src/bitboard.h','src/bitboard.cpp','src/attacks.h','src/attacks.cpp','src/position.h','src/position.cpp','src/movegen.cpp','src/evaluate.cpp','src/search.cpp','src/uci.cpp','README.md','Copying.txt']
hashes={}
for name in audit_files:
    data=(source_root/name).read_bytes();digest=hashlib.sha256(data).hexdigest()
    assert provenance['files'][name]==digest, name
    hashes[name]={'bytes':len(data),'sha256':digest}
report={
 'schema':'jungle-pikafish-static-feature-audit-v1','audit_date':'2026-12-02',
 'source_commit':provenance['commit'],
 'method':'Independent arithmetic reconstruction of normalized ValidBB, static FullThreats enumeration and raw material bucket selection; not an engine or model run.',
 'source_files':hashes,'psq':psq,'psq_total':offset,
 'valid_pairs':{'labels':labels,'rows':[[vp[p][q] for q in pcs] for p in pcs]},
 'full_threats':{'count':len(keys),'same_color':same,'opposing_color':enemy,
  'by_attacker':{label:counts[str(pc)] for pc,label in zip(pcs,labels)},
  'count_matrix':[[sum(1 for a,_,_,b in keys if a==p and b==q) for q in pcs] for p in pcs],
  'dictionary_order':'attacker AllPieces; source ascending; target piece AllPieces; target square ascending',
  'serialized_key_order':['attacker_piece_code','source_square','target_square','target_piece_code'],
  'dictionary_sha256_compact_json':hashlib.sha256(json.dumps(keys,separators=(',',':')).encode()).hexdigest()},
 'raw_layer_stack':{'rows':bucket_rows,'row_fields':['own_rooks','opponent_rooks','own_knights_cannons','opponent_knights_cannons','raw_bucket'],'used_buckets':sorted({r[-1] for r in bucket_rows}),'stored_fallback':'Not observed: no release weight was loaded.'},
 'network_dimensions':{'positions':16536,'threats':45547,'front_total':62083,'accumulator_per_perspective':1024,'transformed_total':1024,'tail0':32,'tail1':32,'raw_stacks':32}
}
assert report['source_commit']=='3063a28667d141bfb550124b76a7a74215f31d9a'
print(json.dumps(report,ensure_ascii=False,indent=2))
