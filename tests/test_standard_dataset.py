"""New risks: public-prefix split exception and whole-episode quarantine."""
import unittest
from jungle_nnue.data.standard_dataset import family, split_plan, anchor_slots
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import initial_position


class StandardDatasetTests(unittest.TestCase):
    def fixture(self):
        # Same 17-turn history ensures a real post-prefix shared board family.
        g=Game(initial_position())
        from jungle_nnue.engine.rules import legal_moves
        for i in range(17): g.push(legal_moves(g.position)[0])
        return g

    def test_post_prefix_overlap_quarantines_lower_role_and_all_branches(self):
        g=self.fixture(); games=[{'id':'train','role':'train','log':g.to_dict()},
                                 {'id':'confirm','role':'confirmation','log':g.to_dict()}]
        plan=split_plan(games,[],set())
        self.assertEqual(plan['quarantined'],{'train':'cross_role_component'})
        self.assertEqual(plan['roles']['confirmation']['components'],1)
        self.assertTrue(all(v==0 for v in plan['overlap_families'].values()))
        plan=split_plan(games,[],{family(g.position)})
        self.assertFalse(plan['assignments'])
        self.assertEqual(set(plan['quarantined'].values()),{'historical_family'})

    def test_anchor_metadata_never_samples_public_prefix_or_duplicates(self):
        g=self.fixture()
        self.assertEqual(anchor_slots(g),[17])
        self.assertEqual(anchor_slots(Game(initial_position())),[])
        # Board family ignores counters and includes horizontal reflection.
        from jungle_nnue.engine.rules import Position
        p=g.position
        q=Position(tuple(v for y in range(9) for v in p.board[y*7:y*7+7][::-1]),p.side,p.ply+1,p.no_capture+1)
        self.assertEqual(family(p),family(q))

if __name__=='__main__': unittest.main()
