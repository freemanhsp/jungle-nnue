import unittest
from jungle_nnue.decision_selection import select, pair_scores, candidate_subset


class DecisionSelectionTests(unittest.TestCase):
    def test_kl_guard_prevents_chasing_low_regret_and_ties_choose_earlier(self):
        def point(epoch,kl,regret):
            return {'epoch':epoch,'dev':{'metrics':{'teacher_kl':kl},'same_inventory_decisions':{'teacher_utility_regret':regret}}}
        curve=[point(0,.5,.1),point(1,.4,.2),point(2,.42,.05),point(4,.6,0.),point(8,.42,.05)]
        p,r=select(curve)
        self.assertEqual((p['epoch'],r['epoch']),(1,2))

    def test_child_perspective_and_pair_gap_are_applied_individually(self):
        rows=[{'id':str(i)} for i in range(3)]
        d={'children':['0','1','2'],'parent_utilities':[.7,.69,-.3], 'all_children_nonterminal':True,'same_inventory':True,'group_id':'g'}
        # Child L-W orders both reliable pairs correctly; near-tie 0/1 is excluded.
        result=pair_scores(rows,[[.1,.8,.1],[.2,.7,.1],[.6,.3,.1]],[d])
        self.assertEqual(result['pairs'],2);self.assertEqual(result['accuracy'],1.)

    def test_dropped_terminal_candidate_does_not_upgrade_group(self):
        rows=[{'id':str(i),'sample_kind':'natural','target_wld':[.1,.7,.2],'position':{'board':[1,-1]}} for i in range(2)]
        d={'children':['0','1','terminal'],'all_children_nonterminal':False}
        self.assertFalse(candidate_subset(rows,[d])[0]['all_children_nonterminal'])

if __name__=='__main__':unittest.main()
