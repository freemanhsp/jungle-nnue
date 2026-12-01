"""Reuse the identical frozen-model/opening cost probe for eight depth-four games."""
from collections import Counter
import datetime
import json
import statistics
from .data.development import sha256_file
from .data.supervision_study import committed_config
from .engine.depth_match import deep_accepted
from .engine.teacher import write_json
from .transfer_evaluation import frozen
from .transfer_plan import bound, create


def prepare(root):
    source_protocol=root/'configs/experiments/method-transfer-matches-v2.json'
    source_cfg=committed_config(root,source_protocol);frozen(root,source_cfg)
    source=root/source_cfg['cost_archive'];cost=json.loads(source.read_text())
    if cost['protocol_sha256']!=sha256_file(source_protocol):raise ValueError('source cost protocol differs')
    cfg={**source_cfg,'record_date':(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(hours=8)).date().isoformat(),
         'evaluators':{k:v for k,v in source_cfg['evaluators'].items() if k!='scratch'},
         'opening_episode_ids':source_cfg['opening_episode_ids'][:2],
         'pairs':[['candidate','handcrafted'],['trunk','handcrafted']],
         'match_seconds':1800,'match_nodes':40000000,'output':'artifacts/runs/method-transfer/v2/deep-matches',
         'cost_archive':'docs/experiments/nnue-training-method-transfer/deep-match-cost.json',
         'scope':'eight bounded full-depth4 games, same first two public openings as main depth2 comparison; both players deepen'}
    cfg['inputs']={**source_cfg['inputs'],'cost_source':bound(root,source),'cost_source_protocol':bound(root,source_protocol)}
    rows=[r for r in cost['search_rows'] if r['evaluator'] in [*cfg['evaluators'],'handcrafted']]
    estimates={};participation=Counter(n for pair in cfg['pairs'] for n in pair)
    for depth in (2,4):
        selected=[r for r in rows if r['depth']==depth]
        medians={n:statistics.median(r['search']['seconds'] for r in selected if r['evaluator']==n) for n in participation}
        forecast=cfg['safety_factor']*200*len(cfg['opening_episode_ids'])*2*sum(participation[n]*medians[n] for n in participation)
        estimates[str(depth)]={'complete':all(deep_accepted(r['search'],depth) for r in selected),
                              'median_seconds':medians,'forecast_seconds':forecast}
    if not estimates['4']['complete'] or estimates['4']['forecast_seconds']>cfg['match_seconds']:
        raise ValueError('bounded eight-game full-depth4 cost gate failed')
    protocol=root/'configs/experiments/method-transfer-deep-matches-v2.json';create(protocol,cfg)
    output=root/cfg['output'];output.mkdir(parents=True,exist_ok=False)
    report={'protocol_sha256':sha256_file(protocol),'search_rows':rows,'estimates':estimates,'chosen_common_depth':4,
            'elapsed_seconds':0.,'reused_cost_source_sha256':sha256_file(source),'model_inference_performed':False}
    write_json(output/'cost.json',report);create(root/cfg['cost_archive'],report)
    return {'games':8,'depth':4,'forecast_seconds':estimates['4']['forecast_seconds'],'cost_inference_repeated':False}
