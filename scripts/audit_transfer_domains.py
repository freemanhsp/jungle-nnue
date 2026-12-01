#!/usr/bin/env python3
"""Bounded train/dev-only feature support and source activation diagnostics."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch
from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.standard_training_inputs import load
from jungle_nnue.data.supervision_study import committed_config, provenance
from jungle_nnue.features import extract_features, FEATURE_SCHEMA
from jungle_nnue.method_transfer import bindings, source_model
from jungle_nnue.training import tensors
from jungle_nnue.engine.teacher import write_json

parser=argparse.ArgumentParser();parser.add_argument('--protocol',type=Path,required=True);args=parser.parse_args()
root=Path(__file__).resolve().parents[1];protocol=args.protocol.resolve();cfg=committed_config(root,protocol);bindings(root,cfg)
output=root/cfg['output']
if output.exists():raise ValueError('preserve domain audit')
old=[json.loads(line) for line in (root/cfg['inputs']['old_train']['path']).read_text().splitlines()]
standard=load(root,json.loads((root/cfg['inputs']['manifest']['path']).read_text()))
domains={'source-train':old,'target-train':standard['train'],'target-dev':standard['dev']}
result={'domains':{},'source_activations':[]};torch.set_num_threads(2)
for name,rows in domains.items():
    support=defaultdict(set)
    for r in rows:
        for i in extract_features(r,FEATURE_SCHEMA).active_ids:support[i].add(r['group_id'])
    result['domains'][name]={'rows':len(rows),'components':len({r['group_id'] for r in rows}),
                            'active_position_ids':len(support),'support_le2':sum(len(g)<=2 for g in support.values()),
                            'context_ranges':[[min(r['common_globals'][i] for r in rows),max(r['common_globals'][i] for r in rows)] for i in range(17)]}
    for seed in cfg['seeds']:
        model=source_model(root,cfg['inputs']['source'+str(seed)])
        indices=np.linspace(0,len(rows)-1,min(len(rows),cfg['max_activation_rows']),dtype=int)
        inputs=tensors([rows[i] for i in indices],FEATURE_SCHEMA)[0]
        ids,mask,context=inputs
        with torch.no_grad():
            pieces=(model.core.pieces(ids)*mask.unsqueeze(-1)).sum(1)
            globals_=model.core.context(context)
            hidden=pieces+globals_+model.core.hidden_bias
        result['source_activations'].append({'domain':name,'seed':seed,'sample_rows':len(indices),
            'inactive_fraction':float((hidden<=0).float().mean()),'upper_saturated_fraction':float((hidden>=1).float().mean()),
            'dead_units_on_sample':int((hidden<=0).all(0).sum()),'always_upper_units_on_sample':int((hidden>=1).all(0).sum()),
            'piece_contribution_abs_mean':float(pieces.abs().mean()),'context_contribution_abs_mean':float(globals_.abs().mean())})
result.update(provenance(root,protocol));result['confirmation_opened']=False;result['training_performed']=False
result['interpretation']='different domain support and activation patterns are descriptive; no context relabeling and no isolated causal explanation'
output.parent.mkdir(parents=True,exist_ok=True);write_json(output,result)
print(json.dumps({k:{f:v[f] for f in ('rows','components','active_position_ids','support_le2')} for k,v in result['domains'].items()}))
