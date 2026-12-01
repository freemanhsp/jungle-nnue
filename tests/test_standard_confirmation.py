"""Held-out role boundary and terminal removal at the new scoring boundary."""
from dataclasses import replace
import unittest
from jungle_nnue.engine.rules import initial_position, legal_moves, play
from jungle_nnue.standard_confirmation import confirmed_rows

class StandardConfirmationTests(unittest.TestCase):
    def fixture(self, role='confirmation'):
        p=initial_position(); child=play(p,legal_moves(p)[0]); terminal=replace(p,ply=400)
        candidates=[{'id':name,'episode_id':'e','kind':kind,'position':state.to_dict(),'parent_id':parent,'move':move}
                    for name,kind,state,parent,move in [('a','anchor',p,None,None),
                         ('b','natural',child,'a',legal_moves(p)[0].to_list()),('t','anchor',terminal,None,None)]]
        package={'split_plan':{'assignments':{'e':{'role':role,'group_id':'g'}}},'decisions':[]}
        responses={c['id']:{'state':{'side':c['position']['side']},'winner':0 if c['id']=='t' else None,
                            'search_stages':[{'values':{'white_wld':[.1,.7,.2]}}]} for c in candidates}
        return package,candidates,responses

    def test_nonconfirmation_candidate_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'non-confirmation'):
            confirmed_rows(*self.fixture('train'))

    def test_terminal_audit_row_is_excluded_and_remaining_mass_is_rebalanced(self):
        all_rows,selected,_=confirmed_rows(*self.fixture())
        self.assertEqual(len(all_rows),3)
        self.assertEqual([r['id'] for r in selected],['a','b'])
        self.assertEqual([r['weight'] for r in selected],[.5,.5])
        self.assertEqual(all_rows[-1]['target_wld'],[0.,0.,1.])

if __name__=='__main__':
    unittest.main()
