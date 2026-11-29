"""Portable input ablation and first-C gate/scoring risks, using tiny fixtures."""
import gzip
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from jungle_nnue.convergence_evaluation import evaluate, freeze, verify_sources
from jungle_nnue.convergence_training import export_selected
from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.research import write_split
from jungle_nnue.features import FEATURE_SCHEMA
from jungle_nnue.piece_sharing import CHECKPOINT_SCHEMA, make_model
from jungle_nnue.training import tensors
from test_supervision_data import row

ROOT = Path(__file__).resolve().parents[1]


def fixture_model(folder, mode, rows, constant=False):
    folder.mkdir()
    spec = {'input': mode, 'hidden': 2, 'schema': FEATURE_SCHEMA}
    model = make_model(spec)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        if constant:
            model.core.output.bias.copy_(torch.tensor([math.log(.6), math.log(.3), math.log(.1)]))
        else:
            model.core.pieces.weight[0, 0] = .2
            model.core.context.weight[0, 0] = .3
            model.core.output.weight[0, 0] = 1
            model.core.output.weight[1, 0] = -1
    torch.save({'schema': CHECKPOINT_SCHEMA, 'spec': spec, 'state': model.state_dict()}, folder / 'selected.pt')
    with gzip.open(folder / 'dev-selected.jsonl.gz', 'wt') as stream:
        json.dump({'probabilities': model(*tensors(rows)[0]).softmax(1).tolist()}, stream)
    info = export_selected(folder, spec, rows)
    return spec, info


class ConvergenceTests(unittest.TestCase):
    def test_portable_export_keeps_context_ablation_and_hand_probability(self):
        record = row('dev', 0)
        record['common_globals'][0] = .5
        with tempfile.TemporaryDirectory() as directory:
            for mode in ('full', 'presence', 'presence_board'):
                folder = Path(directory) / mode
                _, info = fixture_model(folder, mode, [record])
                h = .2 if mode == 'presence_board' else .35
                denominator = math.exp(h) + math.exp(-h) + 1
                with gzip.open(folder / 'dev-cpu.jsonl.gz', 'rt') as stream:
                    p = json.load(stream)['probabilities'][0]
                for actual, expected in zip(p, [math.exp(h) / denominator, math.exp(-h) / denominator, 1 / denominator]):
                    self.assertAlmostEqual(actual, expected, places=7)
                self.assertLess(info['max_probability_error'], 1e-6)

    def test_no_C_read_before_freeze_checks_and_one_complete_evaluation(self):
        policy = json.loads((ROOT / 'configs/experiments/feature-convergence-budget-v1.json').read_text())['confirmation']
        rows = [row('a', 0), row('a', 1), row('b', 7, target=(0, 1, 0))]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, training = root / 'data', root / 'training'
            data.mkdir()
            training.mkdir()
            stats = write_split(data / 'test.jsonl', rows)
            manifest = {'dataset_id': 'data-supervision-v1', 'test_model_evaluated': False,
                        'isolation': {'overlap': {'medium_test_group': 0}}, 'splits': {'test': stats}}
            (data / 'manifest.json').write_text(json.dumps(manifest))
            trials = []
            for name, mode in [('f1-h64', 'full'), ('presence-h64', 'presence'), ('presence-board-h64', 'presence_board')]:
                for seed in (1729, 1730, 1731):
                    folder = training / f'medium-{name}-seed{seed}'
                    spec, info = fixture_model(folder, mode, rows, constant=True)
                    trial = {'model_id': name, 'seed': seed, 'directory': folder.name, 'spec': spec,
                             'selected_step': 0, 'portable_export': info,
                             'artifacts': {f: {'sha256': sha256_file(folder / f)} for f in ('model.json', 'selected.pt')}}
                    (folder / 'result.json').write_text(json.dumps(trial))
                    trials.append(trial)
            source = {'protocol': {'experiment_id': 'feature-convergence-budget-v1', 'confirmation': policy,
                      'dataset_manifest_sha256': sha256_file(data / 'manifest.json')}, 'trials': trials,
                      'test_files_opened': False, 'baselines': {'medium': {'row': {'wld': [.6, .3, .1]}, 'group': {'wld': [.5, .4, .1]}}}}
            (training / 'result.json').write_text(json.dumps(source))
            (training / 'verification.json').write_text(json.dumps({'result_sha256': sha256_file(training / 'result.json'),
                'budget_sources_verified': True, 'trials_checked': 9}))
            protocol = root / 'frozen.json'
            with patch('builtins.print'):
                config = freeze(ROOT, data, training, protocol)
            (data / 'test.jsonl').rename(data / 'hidden-C')
            with patch('jungle_nnue.convergence_evaluation.committed_config', return_value=config):
                verify_sources(ROOT, data, training, protocol)
                victim = training / trials[0]['directory'] / 'model.json'
                original = victim.read_bytes()
                victim.write_text('tampered')
                with self.assertRaisesRegex(ValueError, 'frozen file changed'):
                    verify_sources(ROOT, data, training, protocol)
                victim.write_bytes(original)
                (data / 'hidden-C').rename(data / 'test.jsonl')
                with patch('builtins.print'):
                    result = evaluate(ROOT, data, training, protocol, root / 'output')
                self.assertAlmostEqual(result['aggregate']['f1-h64']['seed_mean']['equal_group_cross_entropy'],
                                       (-math.log(.6) - math.log(.3)) / 2, places=6)
                self.assertTrue(all(c['percentile_interval'] == [0, 0] for c in result['comparisons']))
                self.assertFalse(result['both_presence_variants_support_improvement'])
                with self.assertRaisesRegex(ValueError, 'preserve'):
                    evaluate(ROOT, data, training, protocol, root / 'output')


if __name__ == '__main__':
    unittest.main()
