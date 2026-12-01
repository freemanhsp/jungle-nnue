"""Check selected checkpoints, exports, metric selection and order; never optimize."""
from collections import defaultdict
import gzip
import json
import time
import numpy as np
import torch
from .data.development import sha256_file
from .data.standard_training_inputs import load
from .data.supervision_study import committed_config
from .engine.teacher import write_json
from .standard_evaluation import PortableEvaluator, teacher_scores, decision_scores
from .standard_training import SPECS, initialize
from .supervision_training import StudyNetwork, digest_state, numpy_probabilities
from .training import tensors


def verify(root, protocol, output):
    cfg = committed_config(root, protocol); tick = time.perf_counter()
    for item in cfg['inputs'].values():
        if sha256_file(root/item['path']) != item['sha256']:
            raise ValueError('frozen input changed before verification')
    if output.exists():
        raise ValueError('refuse to overwrite training verification')
    folder = root/cfg['output']; report = json.loads((folder/'result.json').read_text())
    protocol_hash = sha256_file(protocol)
    if report['protocol_sha256'] != protocol_hash or report['confirmation_opened']:
        raise ValueError('training protocol or confirmation boundary differs')
    expected = {(c, s) for c in cfg['conditions'] for s in cfg['seeds']}
    if len(report['results']) != len(expected) or {(r['condition'], r['seed']) for r in report['results']} != expected:
        raise ValueError('training trial membership differs')
    manifest = json.loads((root/cfg['inputs']['manifest']['path']).read_text())
    rows = load(root, manifest)
    decisions = json.loads((root/cfg['inputs']['decisions']['path']).read_text())
    torch.set_num_threads(2); models = []; summaries = defaultdict(list); max_error = 0.; max_metric_error = 0.
    for r in report['results']:
        name, seed = r['condition'], r['seed']; trial = folder/(name+'-seed'+str(seed))
        if json.loads((trial/'result.json').read_text()) != r:
            raise ValueError('trial and aggregate result differ')
        for filename, expected_hash in r['files_sha256'].items():
            if sha256_file(trial/filename) != expected_hash:
                raise ValueError('saved trial artifact changed')
        curve = json.loads((trial/'curve.json').read_text())
        if [c['step'] for c in curve] != cfg['training']['checkpoints']:
            raise ValueError('completed checkpoints differ')
        best = min(curve, key=lambda c: c['metrics']['dev']['teacher_kl'])
        checkpoint = torch.load(trial/'selected.pt', map_location='cpu', weights_only=True)
        if (checkpoint['schema'] != 'jungle-standard-teacher-checkpoint-v1' or checkpoint['spec'] != SPECS[name]
                or checkpoint['seed'] != seed or checkpoint['step'] != best['step'] or r['selected_step'] != best['step']
                or checkpoint['manifest_sha256'] != cfg['inputs']['manifest']['sha256']):
            raise ValueError('checkpoint selected identity differs')
        initial = initialize(name, seed)
        if digest_state(initial) != r['initial_sha256']:
            raise ValueError('initial state identity differs')
        model = StudyNetwork(checkpoint['spec']); model.load_state_dict(checkpoint['model']); model.eval()
        if digest_state(model) == digest_state(initial):
            raise ValueError('selected parameters were not updated')
        if sum(p.numel() for p in model.parameters()) != r['parameters']:
            raise ValueError('parameter count differs')
        item = {'condition': name, 'seed': seed, 'selected_step': best['step'],
                'path': (trial/'model.json').relative_to(root).as_posix(), 'sha256': sha256_file(trial/'model.json'),
                'checkpoint_path': (trial/'selected.pt').relative_to(root).as_posix(), 'checkpoint_sha256': sha256_file(trial/'selected.pt')}
        portable = PortableEvaluator(root, item, protocol_hash)
        scores = {}
        for split in ('train', 'dev'):
            data = tensors(rows[split], SPECS[name]['schema'])
            with torch.no_grad(): actual = model(*data[0]).softmax(1).numpy()
            reference = numpy_probabilities(model, data[0])
            cpu = np.asarray([portable.model.predict(row) for row in rows[split]])
            error = max(float(np.abs(actual-reference).max()), float(np.abs(cpu-reference).max()))
            max_error = max(max_error, error)
            if error > 1e-5:
                raise ValueError('restored/portable forward differs')
            scores[split] = teacher_scores(rows[split], cpu.tolist())
            for key in ('teacher_kl', 'teacher_cross_entropy', 'teacher_entropy', 'utility_mse'):
                difference = abs(scores[split][key]-best['metrics'][split][key])
                max_metric_error = max(max_metric_error, difference)
                if difference > 1e-5:
                    raise ValueError('selected curve and independent metric differ')
            if split == 'dev':
                with gzip.open(trial/'dev-predictions.json.gz', 'rt') as stream:
                    saved = json.load(stream)
                if saved['ids'] != [row['id'] for row in rows[split]] or float(np.abs(reference-saved['probabilities']).max()) > 1e-12:
                    raise ValueError('saved selected prediction identity differs')
                choices = decision_scores(rows[split], cpu.tolist(), decisions)
                for key, value in r['dev_decisions'].items():
                    if key in choices and isinstance(value, (int, float)) and abs(value-choices[key]) > 1e-10:
                        raise ValueError('independent decision metric differs')
        summaries[name].append({'seed': seed, 'selected_step': best['step'], 'train': scores['train'],
                                'dev': scores['dev'], 'dev_decisions': choices})
        models.append(item)
    for seed in cfg['seeds']:
        if len({r['order_sha256'] for r in report['results'] if r['seed'] == seed}) != 1:
            raise ValueError('conditions used different minibatch orders')
    execution = json.loads((folder/'execution.json').read_text())
    size = sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())
    if execution['elapsed_seconds'] > cfg['limits']['seconds'] or size > cfg['limits']['artifact_bytes']:
        raise ValueError('training budget exceeded')
    result = {'schema': 'jungle-standard-training-verification-v1', 'trials': len(models),
              'training_rows': len(rows['train']), 'dev_rows': len(rows['dev']), 'maximum_forward_error': max_error,
              'maximum_curve_metric_error': max_metric_error, 'summary': dict(summaries), 'models': models,
              'training_result_sha256': sha256_file(folder/'result.json'), 'execution_sha256': sha256_file(folder/'execution.json'),
              'protocol_sha256': protocol_hash, 'manifest_sha256': cfg['inputs']['manifest']['sha256'],
              'training_seconds': execution['elapsed_seconds'], 'training_artifact_bytes': size,
              'confirmation_opened': False, 'optimizer_executed_by_verifier': False, 'verification_seconds': time.perf_counter()-tick}
    write_json(output, result); return result
