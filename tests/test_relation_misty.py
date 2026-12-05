"""Selection identity, foreign receipts and fixed comparison budget risks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from jungle_nnue.data.development import sha256_file
from jungle_nnue.engine.relation_misty import (SCHEMA, MODES, LIMITS, TIERS,
    relation_players, load_relation_models, validate_protocol)


def training():
    trials = []
    for mode in ('none', 'full', 'dedup', 'relative', 'terrain'):
        for condition in ('N', 'C10', 'C100'):
            for seed in (1729, 1730, 1731):
                trials.append({'mode': mode, 'data_condition': condition, 'seed': seed,
                    'selected_step': 768, 'spec': {'hidden': 128, 'mode': mode, 'mirror': True},
                    'binding': {'mode': mode, 'condition': condition, 'seed': seed, 'step': 768},
                    'path': f'{mode}-{condition}-{seed}.json', 'sha256': 'a' * 64,
                    'selected_sha256': 'b' * 64})
    return {'schema': 'jungle-relation-training-result-v1', 'trials': trials}


class RelationMistyTests(unittest.TestCase):
    def test_selected_models_require_complete_unique_training_and_correct_binding(self):
        result = training(); players = relation_players(result)
        self.assertEqual(set(players), {'P-C100-seed1729', 'PT-full-C100-seed1729',
                                       'PT-terrain-C100-seed1729'})
        for change in ('missing', 'duplicate', 'binding', 'spec'):
            bad = copy.deepcopy(result)
            selected = next(t for t in bad['trials'] if t['mode'] == 'terrain'
                            and t['data_condition'] == 'C100' and t['seed'] == 1729)
            if change == 'missing': bad['trials'].pop()
            elif change == 'duplicate': bad['trials'][-1] = bad['trials'][0]
            elif change == 'binding': selected['binding']['seed'] = 1731
            else: selected['spec']['mirror'] = False
            with self.assertRaises(ValueError): relation_players(bad)

    def test_foreign_verification_is_rejected_before_model_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); result = training()
            (root / 'training.json').write_text(json.dumps(result))
            (root / 'verified.json').write_text(json.dumps({
                'passed': True, 'trajectories': 45, 'training_result_sha256': 'c' * 64}))
            cfg = {'players': relation_players(result)}
            for key, file in [('training_result', 'training.json'),
                              ('training_verification', 'verified.json')]:
                cfg[key] = {'path': file, 'sha256': sha256_file(root / file)}
            with self.assertRaisesRegex(ValueError, 'matching verified frozen'):
                load_relation_models(root, cfg)

    def test_comparison_cannot_change_seed_tier_search_or_batch_size(self):
        cfg = {'schema': SCHEMA, 'opening_count': 2, 'opening_plies': 16,
               'students': {name + '-C100-seed1729': {
                   'model': name + '-C100-seed1729', 'search': 'optimized', 'limits': LIMITS}
                   for name in MODES.values()}, 'tiers': TIERS, 'noise': 0, 'seed': 1729,
               'referee': 'jungle-scoring0-draw-none-v1:400/200/NONE', 'den_extension': False,
               'match_seconds': 900, 'max_nodes': 200000000, 'artifact_bytes': 100000000,
               'probe_seconds': 90, 'verification_seconds': 300}
        validate_protocol(cfg)
        for change in ('seed', 'tier', 'time', 'count', 'extension'):
            bad = copy.deepcopy(cfg)
            if change == 'seed': bad['seed'] = 1730
            elif change == 'tier': bad['tiers']['Misty-D2']['depth'] = 3
            elif change == 'time': bad['students']['P-C100-seed1729']['limits']['time_limit'] = .2
            elif change == 'count': bad['opening_count'] = 4
            else: bad['den_extension'] = True
            with self.assertRaises(ValueError): validate_protocol(bad)


if __name__ == '__main__':
    unittest.main()
