"""Protocol completeness, side/coordinate identity, and illegal native replies."""
import unittest
from jungle_nnue.engine.native_misty import fen, parse_reply
from jungle_nnue.engine.rules import initial_position, Position, Rules

class MistyInterfaceTests(unittest.TestCase):
    def test_fen_matches_known_native_initial_and_carries_clocks(self):
        p=initial_position()
        self.assertEqual(fen(p),'t5l/1c3d1/e1w1p1r/7/7/7/R1P1W1E/1D3C1/L5T b 0 1')
        q=Position(p.board,-1,39,17,Rules(400,200))
        self.assertTrue(fen(q).endswith(' r 17 20'))

    def test_native_coordinate_is_not_ui_coordinate(self):
        lines=['info depth 2 nodes 166 time 0 score cp 0 pv a7a6','bestmove a7a6']
        s=parse_reply(lines,initial_position(),{'depth':2,'nodes':10000})
        self.assertEqual(s['move'],[42,35]);self.assertEqual(s['completed_depth'],2)
        self.assertTrue(s['pv_is_root_move_only'])

    def test_fail_closed_for_missing_depth_ambiguous_score_or_illegal_move(self):
        p=initial_position();limits={'depth':2,'nodes':10000}
        for lines in (["info nodes 10 time 1 score cp 2 pv a7a6","bestmove a7a6"],
                      ["info depth 2 nodes 1 time 0 score cp 0 pv a1b1","bestmove a1b1"],
                      ["bestmove (none)"],
                      ["info depth 2 nodes 1 time 0 score cp 0 pv a7a6"]*2+["bestmove a7a6"]):
            with self.assertRaises(ValueError):parse_reply(lines,p,limits)

    def test_abort_research_ticks_are_charged_but_excessive_consumption_rejected(self):
        limits={'depth':2,'nodes':10000}
        lines=['info depth 2 nodes 10003 time 1 score cp 0 pv a7a6','bestmove a7a6']
        s=parse_reply(lines,initial_position(),limits)
        self.assertEqual(s['nodes'],10003);self.assertEqual(s['node_cap_overshoot'],3)
        with self.assertRaises(ValueError):
            parse_reply([lines[0].replace('10003','10006'),lines[1]],initial_position(),limits)

if __name__=='__main__':unittest.main()
