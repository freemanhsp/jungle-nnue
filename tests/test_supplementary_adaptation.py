"""Independent risks at the external-format/complete-history boundary."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.label_production import checked_task
from jungle_nnue.data.supplementary_adaptation import (Acquisition, ATTRIBUTES,
    mistboard_record, openml_records, parse_fen, replay_candidates, source_square, sustech_records)
from jungle_nnue.data.supplementary_download import digest
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import Move, Rules, initial_position

PROVENANCE = {'source_game_id': 'fixture', 'raw_sha256': 'fixture-bound-in-caller'}


def chapter(move='a1-a2', fen='t5l/1c3d1/e1w1p1r/7/7/7/R1P1W1E/LD3C1/6T b 1 1'):
    return f'<h2>Moves</h2><ol><li>{move}</li></ol><p>FEN: <code>{fen}</code></p>'.encode()


class SupplementaryAdaptationTests(unittest.TestCase):
    def test_coordinate_and_fen_orientation(self):
        self.assertEqual(source_square('a1'), 62)
        self.assertEqual(source_square('g9'), 0)
        fen = parse_fen('t5l/1c3d1/e1w1p1r/7/7/7/R1P1W1E/1D3C1/L5T r 0 1')
        self.assertEqual(fen['board'][62], 7)
        self.assertEqual(fen['board'][0], -7)
        self.assertEqual(fen['board'][56], 6)
        for malformed in ('7/7 r 0 1', '7/7/7/7/7/7/7/7/7 r',
                          '7/7/7/7/7/7/7/7/8 r 0 1', '7/7/7/7/7/7/7/7/7 x 0 1'):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                parse_fen(malformed)

    def test_full_history_and_final_side_conflict_are_not_equivalent(self):
        good = mistboard_record(chapter(), PROVENANCE)
        self.assertEqual(good['status'], 'verified')
        self.assertEqual(good['log']['moves'][0]['move'], [62, 55])
        bad = mistboard_record(chapter(fen='t5l/1c3d1/e1w1p1r/7/7/7/R1P1W1E/LD3C1/6T r 1 1'), PROVENANCE)
        self.assertTrue(bad['full_replay_verified'])
        self.assertEqual(bad['status'], 'final_metadata_conflict')
        self.assertFalse(bad['final_checks']['side'])
        self.assertEqual(replay_candidates([bad])[0], [])
        with self.assertRaises(ValueError):
            checked_task(good)

    def test_ambiguous_notation_and_illegal_replay_are_retained_or_rejected(self):
        with self.assertRaises(ValueError):
            mistboard_record(chapter(move='a1-a2!?'), PROVENANCE)
        record = mistboard_record(chapter(move='a1-b3',
            fen='t5l/1c3d1/e1w1p1r/7/7/7/R1P1W1E/1D3C1/L5T r 0 1'), PROVENANCE)
        self.assertEqual(record['status'], 'illegal_replay')
        self.assertEqual(record['replay_error']['ply'], 1)
        self.assertFalse(record['full_replay_verified'])
        with self.assertRaises(ValueError):
            mistboard_record(chapter() + chapter(), PROVENANCE)

    def test_arff_preserves_unknowns_and_source_class(self):
        newline = chr(10)
        header = '@relation fixture' + newline + ''.join('@attribute ' + a + newline for a in ATTRIBUTES) + '@data' + newline
        rows = list(openml_records((header + '0,1,8,7,0,8,w' + newline).encode(), PROVENANCE))
        self.assertEqual(rows[0]['pieces'][0]['animal'], 'rat')
        self.assertEqual(rows[0]['pieces'][1]['animal'], 'elephant')
        self.assertIsNone(rows[0]['side'])
        self.assertIsNone(rows[0]['board_candidate'])
        self.assertIsNone(rows[0]['no_capture'])
        self.assertEqual(rows[0]['source_class'], 'w')
        self.assertFalse(rows[0]['source_class_is_standard_teacher_label'])
        for line in ('0,1,8,7,1,8,w', '0,1,9,7,0,8,w', '0,1,8,7,0,8,win'):
            with self.subTest(line=line), self.assertRaises(ValueError):
                list(openml_records((header + line + newline).encode(), PROVENANCE))

    def test_teaching_side_is_explicit_but_counters_are_not_fabricated(self):
        raw = b'''Board 1: Test fixture
final Builder builder = new Builder();
builder.setPiece(new Lion(62, PlayerColor.BLUE));
builder.setPiece(new Rat(14, PlayerColor.RED));
builder.setNextMovePlayer(PlayerColor.RED);
return builder.build();
'''
        row = list(sustech_records(raw, PROVENANCE))[0]
        self.assertEqual(row['board_candidate'][62], 7)
        self.assertEqual(row['board_candidate'][14], -1)
        self.assertEqual(row['side'], -1)
        self.assertIsNone(row['ply'])
        self.assertIsNone(row['history'])
        with self.assertRaises(ValueError):
            list(sustech_records(raw + b'builder.mutateUnknownState();', PROVENANCE))
        with self.assertRaises(ValueError):
            list(sustech_records(raw.replace(b'Lion(62', b'Lion(22'), PROVENANCE))

    def test_acquisition_raw_hash_and_path_binding(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = b'original'
            (root / 'raw.bin').write_bytes(data)
            manifest = {'schema': 'jungle-supplementary-acquisition-v1', 'resources': {
                'url': {'path': 'raw.bin', 'http_status': 200, 'complete': True,
                        'sha256': digest(data), 'bytes': len(data)}}}
            (root / 'acquisition.json').write_text(json.dumps(manifest))
            self.assertEqual(Acquisition(root).read('url')[0], data)
            (root / 'raw.bin').write_bytes(b'modified')
            with self.assertRaises(ValueError):
                Acquisition(root).read('url')
            manifest['resources']['url']['path'] = '../outside.bin'
            (root / 'acquisition.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                Acquisition(root).read('url')

    def test_terminal_board_still_connects_source_group(self):
        game = Game(initial_position(Rules(max_plies=17)))
        for ply in range(17):
            moves = ((62, 55), (0, 7), (55, 62), (7, 0))
            game.push(Move(*moves[ply % 4]))
        record = {'source_game_id': 'terminal-fixture', 'full_replay_verified': True,
                  'status': 'verified', 'log': game.to_dict(), 'provenance': PROVENANCE}
        candidates, report = replay_candidates([record])
        self.assertEqual(candidates, [])
        self.assertEqual(report['unique_games'], 1)
        self.assertEqual(report['connected_components'], 1)


if __name__ == '__main__':
    unittest.main()

