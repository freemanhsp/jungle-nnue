"""Same-inventory clues from D and previously saved F1 predictions, no inference."""
from collections import defaultdict
import gzip
import json
import math
import statistics
from .development import sha256_file
from .supervision_study import group_mass, write_json


def run(root, dataset, previous, output):
    manifest=json.loads((dataset/'manifest.json').read_text())
    rows=[json.loads(line) for line in (dataset/'dev.jsonl').read_text().splitlines()]
    old=json.loads((previous/'result.json').read_text())
    if not manifest['fingerprints']['dev']['exact_hard_reuse']:
        raise ValueError('D identities changed; old predictions cannot be reused directly')
    predictions=[]; files=[]
    for seed in (1729,1730,1731):
        trial=next(t for t in old['trials'] if t['model_id']=='f1-h64' and t['seed']==seed)
        p=previous/trial['directory']/'dev-selected.jsonl.gz'
        if sha256_file(p)!=trial['artifacts'][p.name]['sha256']: raise ValueError('prediction hash changed')
        with gzip.open(p,'rt') as stream: predictions.append(json.load(stream)['probabilities'])
        files.append({'path':p.relative_to(root).as_posix(),'sha256':sha256_file(p)})
    mass=group_mass(rows)
    teacher=[r['search_wld'][0]-r['search_wld'][1] for r in rows]
    errors=[statistics.mean((p[i][0]-p[i][1]-(r['target_wld'][0]-r['target_wld'][1]))**2 for p in predictions)
            for i,r in enumerate(rows)]
    def inventory(r): return tuple(sorted(p for p in r['board'] if p))
    def phase(r):
        n=r['metadata']['turn_after_start']; return '0-63' if n<64 else '64-127' if n<128 else '128+'
    def context(r):
        v=r['common_globals'][-1]; return 'negative' if v<-.05 else 'positive' if v>.05 else 'near_zero'
    axes={'all':lambda r:'all','source':lambda r:str(r['source']['training_step']),
          'phase':phase,'utility_context':context,
          'joint':lambda r:str(r['source']['training_step'])+':'+phase(r)+':'+context(r),
          'exact_context':lambda r:tuple(r['common_globals'])}
    summary={}
    for name, key in axes.items():
        buckets=defaultdict(list)
        for i,r in enumerate(rows): buckets[(inventory(r),key(r))].append(i)
        supported=[ids for ids in buckets.values() if len({tuple(rows[i]['board']) for i in ids})>=2
                   and len({rows[i]['group_id'] for i in ids})>=2]
        ids=sorted({i for cell in supported for i in cell}); total=sum(mass[i] for i in ids)
        variance=0
        for cell in supported:
            w=sum(mass[i] for i in cell); avg=sum(mass[i]*teacher[i] for i in cell)/w
            variance+=sum(mass[i]*(teacher[i]-avg)**2 for i in cell)
        summary[name]={'supported_inventory_stratum_buckets':len(supported),'rows':len(ids),
            'groups':len({rows[i]['group_id'] for i in ids}),'D_group_mass':total,
            'within_bucket_teacher_wl_sd':math.sqrt(variance/total) if total else None,
            'f1_seed_mean_hard_wl_mse':sum(mass[i]*errors[i] for i in ids)/total if total else None}
    result={'experiment_date':'2026-11-30','dataset_manifest_sha256':sha256_file(dataset/'manifest.json'),
            'previous_result_sha256':sha256_file(previous/'result.json'),'prediction_files':files,
            'axes':summary,'model_inference':False,'new_training':False,'e_opened':False,
            'interpretation':'same signed inventory with distinct boards and >=2 components; weighted variance is positional clue, not causal proof or sibling move ranking; coarse strata do not equate all inputs'}
    write_json(output,result); return result
