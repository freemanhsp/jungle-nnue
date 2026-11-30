"""Copy existing frozen tensors to portable JSON; never train or select a model."""

import json
from pathlib import Path
import random

from ..data.development import sha256_file
from ..features import FEATURE_SCHEMA, extract_features
from ..inference import MODEL_SCHEMA
from .context import observation
from .evaluation import EVALUATOR_SCHEMA, FrozenEvaluator
from .rules import Position, adjudicate, initial_position, legal_moves, play


def export_frozen(root: Path, protocol: dict, output: Path) -> dict:
    import torch
    from ..model import feature_batch
    from ..supervision_training import StudyNetwork
    if output.exists():
        raise ValueError("preserve existing engine exports")
    freeze_path = root/protocol['freeze']
    freeze = json.loads(freeze_path.read_text())
    if freeze['D_selected_nnue_condition'] != 'f1-h64-soft':
        raise ValueError("source route changed")
    frozen = {(m['condition'],m['seed']):m for m in freeze['models']}
    for item in protocol['models']:
        if frozen.get((item['condition'],item['seed'])) != item or sha256_file(root/item['checkpoint']) != item['sha256']:
            raise ValueError("frozen checkpoint identity differs")
    rows = [Position.from_dict(case['position']) for case in protocol['cases']]
    rng = random.Random(27182)
    p = initial_position()
    for _ in range(64):
        rows.append(p)
        p = play(p,rng.choice(legal_moves(p)))
        if adjudicate(p) is not None:
            p = initial_position()
    features = [extract_features(observation(p)) for p in rows]
    tensors = feature_batch(features)
    output.mkdir(parents=True)
    exports = []
    for item in protocol['models']:
        checkpoint = torch.load(root/item['checkpoint'],map_location='cpu',weights_only=True)
        if (checkpoint['schema'] != 'jungle-paired-value-checkpoint-v1' or checkpoint['spec'] != item['spec']
                or checkpoint['selected_step'] != item['selected_step']):
            raise ValueError("checkpoint semantics differ")
        model = StudyNetwork(item['spec'])
        model.load_state_dict(checkpoint['state'],strict=True)
        model.eval()
        with torch.no_grad():
            expected = model(*tensors).softmax(1).tolist()
        state = checkpoint['state']
        table = state['core.pieces.weight']
        if item['spec']['input'] == 'presence':
            table = table.repeat_interleave(63,dim=0)
        document = {'schema':EVALUATOR_SCHEMA,'condition':item['condition'],'seed':item['seed'],
                    'source_checkpoint_sha256':item['sha256'],'freeze_sha256':sha256_file(freeze_path),
                    'selected_step':item['selected_step'],
                    'model':{'schema':MODEL_SCHEMA,'feature_schema':FEATURE_SCHEMA,'hidden':item['spec']['hidden'],
                             'rules':{'scoring':0,'draw':'draw','loop':'none'},'classes':['win','loss','draw'],
                             'activation':'clip_0_1','source_dtype':'float32',
                             'weights':{'pieces':table.tolist(),'context':state['core.context.weight'].tolist(),
                                        'hidden_bias':state['core.hidden_bias'].tolist(),
                                        'output':state['core.output.weight'].tolist(),
                                        'output_bias':state['core.output.bias'].tolist()}}}
        evaluator = FrozenEvaluator(document)
        actual = [evaluator.probabilities(p) for p in rows]
        error = max(abs(a-b) for p,q in zip(actual,expected) for a,b in zip(p,q))
        if error > 1e-5:
            raise ValueError("portable export probability mismatch")
        path = output/(item['condition']+'.json')
        path.write_text(json.dumps(document,separators=(',',':'))+'\n')
        # Read the exact written model, including dimension/semantics validation.
        restored = FrozenEvaluator.load(path,sha256_file(path))
        if any(restored.probabilities(p) != tuple(q) for p,q in zip(rows,actual)):
            raise ValueError("export roundtrip changed predictions")
        exports.append({'condition':item['condition'],'seed':item['seed'],'path':str(path.relative_to(root)),
                        'sha256':sha256_file(path),'bytes':path.stat().st_size,
                        'checkpoint_sha256':item['sha256'],'selected_step':item['selected_step'],
                        'probability_checks':len(rows),'max_probability_error':error})
    return {'schema':'jungle-engine-export-check-v1','models':exports,'new_training':False,
            'checked_positions':len(rows),'old_dataset_rows_opened':False,
            'scope':'copy frozen float32 tensors; Python float64 inference; presence expanded over squares; no quantization or native speed claim'}
