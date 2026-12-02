"""Synthetic risks: portable equations, all-model freeze, paired openings and PVs."""

import copy
import json
import math
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from jungle_nnue.data.development import sha256_file
from jungle_nnue.engine.context import observation
from jungle_nnue.engine.evaluation import handcrafted
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import Position, Rules
from jungle_nnue.engine.verification import replay
from jungle_nnue.features import FEATURE_SCHEMA, RULES
from jungle_nnue.inference import CPUModel, MODEL_SCHEMA as F1_SCHEMA
from jungle_nnue.leaf_transfer_matches import (FREEZE_SCHEMA, NAMES, FastEvaluator, audit_game,
    check_openings, frozen_models, game_metrics, inventory, make_openings, play_game, summary)
from jungle_nnue.pikafish_transfer.features import FEATURE_SCHEMA as TRANSFER_FEATURE_SCHEMA, feature_dimensions
from jungle_nnue.pikafish_transfer.inference import MODEL_SCHEMA, NUMERICS, TransferCPU, weight_shapes
from jungle_nnue.pikafish_transfer.vocabulary import vocabulary

PROVENANCE = {'protocol_sha256': '1'*64, 'condition': 'synthetic', 'seed': 1729, 'step': 0}
SETTINGS = {'max_depth': 2, 'max_nodes': 1000, 'time_limit': 10.}


def position(pieces, side=1, rules=None):
    board = [0]*63
    for square, piece in pieces.items():
        board[square] = piece
    return Position(tuple(board), side=side, rules=rules or Rules())


def f1_document():
    rng = np.random.default_rng(14)
    shapes = {'pieces': (1008, 64), 'context': (64, 17), 'hidden_bias': (64,),
              'output': (3, 64), 'output_bias': (3,)}
    return {'schema': F1_SCHEMA, 'feature_schema': FEATURE_SCHEMA, 'rules': RULES,
            'classes': ['win', 'loss', 'draw'], 'activation': 'clip_0_1', 'source_dtype': 'float32',
            'hidden': 64, 'provenance': PROVENANCE,
            'weights': {k: (rng.normal(size=shape)*.2).tolist() for k, shape in shapes.items()}}


def transfer_document(relations):
    spec = {'hidden': 4, 'relations': relations, 'mirror': True}; rng = np.random.default_rng(23)
    weights = {k: (rng.normal(size=shape)*.2).tolist() for k, shape in weight_shapes(spec).items()}
    # Both signs, clipped channels, and a nonzero raw skip must reach the fast path.
    weights['hidden_bias'] = [-.4, 2.4, .8, 1.4]
    weights['fc0.bias'][-2:] = [-.75, .25]
    return {'schema': MODEL_SCHEMA, 'feature_schema': TRANSFER_FEATURE_SCHEMA,
            'classes': ['win', 'loss', 'draw'], 'numerics': dict(NUMERICS),
            'spec': spec, 'dimensions': feature_dimensions(spec), 'vocabulary_sha256': vocabulary(relations).sha256,
            'weights': weights, 'provenance': PROVENANCE}


class LeafTransferMatchTests(unittest.TestCase):
    def test_fast_equations_match_portable_for_both_sides_and_relation_modes(self):
        states = [position({17: 2, 10: -1, 24: 1, 6: -8}),
                  position({17: 2, 10: -1, 24: 1, 6: -8}, side=-1),
                  position({21: 6, 24: -3, 62: -8})]
        for relations in ('none', 'both'):
            document = transfer_document(relations)
            oracle = TransferCPU(document)
            fast = FastEvaluator(document, {'kind': 'transfer', **document['spec']}, PROVENANCE)
            for p in states:
                expected = oracle.predict(observation(p))
                np.testing.assert_allclose(fast.probabilities(p), expected, atol=1e-12, rtol=0)
                self.assertAlmostEqual(fast(p), expected[0]-expected[1], places=12)
        forged = copy.deepcopy(document); forged['numerics']['second_scale'] = 2.
        with self.assertRaisesRegex(ValueError, 'unsupported portable'):
            FastEvaluator(forged, {'kind': 'transfer', **document['spec']}, PROVENANCE)

    def test_fast_f1_matches_portable_and_rejects_wrong_identity(self):
        document = f1_document(); oracle = CPUModel(document)
        fast = FastEvaluator(document, {'kind': 'f1'}, PROVENANCE)
        for side in (1, -1):
            p = position({17: 2, 10: -1, 24: 1, 6: -8}, side=side)
            np.testing.assert_allclose(fast.probabilities(p), oracle.predict(observation(p)), atol=1e-12, rtol=0)
        with self.assertRaisesRegex(ValueError, 'provenance'):
            FastEvaluator(document, {'kind': 'f1'}, {**PROVENANCE, 'seed': 1730})

    def test_all_fifteen_hashes_are_checked_even_unplayed_seeds(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); models = []; conditions = {n: 'condition-'+n for n in NAMES}
            for name in NAMES:
                for seed in (1729, 1730, 1731):
                    path = root/f'{name}-{seed}.json'; path.write_text(json.dumps({'synthetic_identity': path.stem}))
                    spec = {'kind': 'f1'} if name in ('O', 'L') else {'kind': 'transfer',
                        'hidden': 256 if name == 'CAP' else 128, 'relations': 'both' if name == 'PT' else 'none', 'mirror': True}
                    models.append({'condition': conditions[name], 'seed': seed, 'spec': spec, 'selected_step': 0,
                                   'path': path.name, 'sha256': sha256_file(path), 'protocol_sha256': '1'*64})
            freeze = root/'freeze.json'
            freeze.write_text(json.dumps({'schema': FREEZE_SCHEMA, 'conditions': conditions, 'models': models}))
            cfg = {'inputs': {'freeze': {'path': freeze.name, 'sha256': sha256_file(freeze)}}}
            _, chosen = frozen_models(root, cfg)
            self.assertEqual(set(chosen), set(NAMES))
            self.assertTrue(all(m['seed'] == 1729 for m in chosen.values()))
            (root/'PT-1731.json').write_text('changed unused seed')
            with self.assertRaisesRegex(ValueError, 'frozen model changed'):
                frozen_models(root, cfg)

    def test_independent_opening_recipe_and_128_color_crossings(self):
        openings = make_openings()
        self.assertEqual(check_openings(openings), 128)
        rows = inventory(); self.assertEqual(len(rows), 128)
        self.assertEqual(len({r['id'] for r in rows}), 128)
        for index in range(0, 128, 2):
            first, second = rows[index:index+2]
            self.assertEqual((first['black'], first['white']), (second['white'], second['black']))
            self.assertEqual(first['opening_index'], second['opening_index'])
        games = [{**r, 'complete': True, 'result': {'winner': 0, 'reason': 'max_plies'}} for r in rows]
        self.assertTrue(all(v['games'] == 16 and v['draws'] == 16 for v in summary(games).values()))
        games[0]['complete'] = False
        self.assertEqual(summary(games)['O / L']['games'], 15)
        self.assertEqual(summary(games)['O / L']['recorded'], 16)

    def test_incomplete_depth_is_preserved_and_never_played(self):
        opening = Game(position({17: 2, 62: -8})).to_dict()
        assignment = inventory()[1]; models = {'O': handcrafted, 'L': handcrafted}
        settings = {**SETTINGS, 'max_nodes': 6}
        record, used = play_game(opening, assignment, models, settings, time.perf_counter()+10, 100)
        self.assertFalse(record['complete']); self.assertEqual(record['turns'], [])
        self.assertEqual(record['log'], opening); self.assertEqual(used, 6)
        self.assertEqual(game_metrics(record)['rejected_nodes'], 6)
        self.assertEqual(record['rejected_search']['search']['completed_depth'], 1)
        audit = audit_game(record, opening, assignment, settings, models, math.inf)
        self.assertEqual(audit['checks']['rejected_searches'], 1)

    def test_completed_game_and_pvs_replay_with_forgery_rejected(self):
        opening = Game(position({17: 2, 62: -8}, rules=Rules(max_plies=4))).to_dict()
        assignment = inventory()[1]; models = {'O': handcrafted, 'L': handcrafted}
        record, used = play_game(opening, assignment, models, SETTINGS, time.perf_counter()+10, 10000)
        self.assertTrue(record['complete']); self.assertEqual(replay(record['log'])[-1], record['log']['final'])
        audit = audit_game(record, opening, assignment, SETTINGS, models, math.inf)
        self.assertEqual(audit['checks']['turns'], len(record['turns']))
        self.assertEqual(game_metrics(record)['nodes'], used)
        self.assertGreater(audit['checks']['pv_moves'], 0)
        forged = copy.deepcopy(record); forged['turns'][0]['search']['value'] += .1
        with self.assertRaisesRegex(ValueError, 'PV leaf score'):
            audit_game(forged, opening, assignment, SETTINGS, models, math.inf)
        forged = copy.deepcopy(record); forged['white'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'color/opening/turn'):
            audit_game(forged, opening, assignment, SETTINGS, models, math.inf)

    def test_proved_one_move_win_is_audited_as_the_only_depth_exception(self):
        opening = Game(position({10: 2, 62: -8})).to_dict()
        assignment = inventory()[1]; models = {'O': handcrafted, 'L': handcrafted}
        record, _ = play_game(opening, assignment, models, SETTINGS, time.perf_counter()+10, 10000)
        self.assertTrue(record['complete']); self.assertEqual(record['log']['result']['winner'], 1)
        self.assertEqual(record['turns'][0]['search']['completed_depth'], 1)
        audit = audit_game(record, opening, assignment, SETTINGS, models, math.inf)
        self.assertEqual(audit['checks']['terminal_proofs'], 1)


if __name__ == '__main__':
    unittest.main()
