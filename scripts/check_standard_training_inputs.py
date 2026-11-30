"""Construct candidate inputs and compare initial forwards; no optimizer/backward."""
import argparse
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from jungle_nnue.data.standard_training_inputs import load
from jungle_nnue.data.supervision_study import committed_config
from jungle_nnue.data.development import sha256_file
from jungle_nnue.features import FEATURE_SCHEMA,SHARED_FEATURE_SCHEMA
from jungle_nnue.supervision_training import numpy_probabilities,digest_state
from jungle_nnue.standard_training import initialize
from jungle_nnue.training import tensors
from jungle_nnue.engine.teacher import write_json

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--protocol',type=Path,default=Path('configs/experiments/standard-dataset-labels-v2.json'))
    args=parser.parse_args(); root=Path(__file__).resolve().parents[1]; cfg=committed_config(root,args.protocol); output=root/cfg['output']
    manifest=json.loads((output/'prepared/manifest.json').read_text()); splits=load(root,manifest)
    torch.set_num_threads(2); rows=splits['train']+splits['dev']; reports=[]; common=[]
    for name,mode,width,schema in [('presence-h64','presence',64,FEATURE_SCHEMA),('f1-h64','full',64,FEATURE_SCHEMA),
                                   ('shared-h64','full',64,SHARED_FEATURE_SCHEMA),('capacity-f1-h72','full',72,FEATURE_SCHEMA)]:
        model=initialize(name,1729).eval()
        data=tensors(rows,schema)
        with torch.no_grad(): predictions=model(*data[0]).softmax(1).numpy()
        if width==64: common.append(predictions)
        delta=float(np.abs(predictions-numpy_probabilities(model,data[0])).max())
        if delta>1e-5: raise ValueError('independent initial forward mismatch')
        changed=copy.deepcopy(rows[:2])
        for r in changed:
            r['target_wld']=[1,0,0]; r['teacher']={'forbidden_hint':[99]*100}; r['episode_outcome']={'winner':999}
        new=tensors(changed,schema)[0]
        if any(not torch.equal(a[:2],b) for a,b in zip(data[0],new)): raise ValueError('labels leaked into model input')
        reports.append({'name':name,'parameters':sum(p.numel() for p in model.parameters()),'initial_sha256':digest_state(model),
                        'initial_forward_max_error':delta,'input_shapes':[list(x.shape) for x in data[0]],'label_metadata_excluded':True})
    common_error=max(float(np.abs(p-common[0]).max()) for p in common)
    if common_error>1e-6: raise ValueError('equal-width conditions have different initial functions')
    report={'trainable_rows':{k:len(v) for k,v in splits.items()},'terminal_rows_excluded':sum(i['rows'] for i in manifest['splits'].values())-len(rows),
            'common_initial_probability_max_error':common_error,
            'models':reports,'manifest_sha256':sha256_file(output/'prepared/manifest.json'),
            'training_started':False,'optimization_steps':0,'confirmation_opened':False}
    write_json(output/'input-check.json',report); print(report)
