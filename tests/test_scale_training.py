import unittest
import torch
from jungle_nnue.scale_training import epoch_batches,earliest_minimum,fit_epochs
from jungle_nnue.data.scale_dataset import levels_for

class ScaleTests(unittest.TestCase):
 def test_epoch_uses_each_row_once_and_avoids_small_tail(self):
  for n in (548,2000,5000):
   batches=epoch_batches(n,64,torch.Generator().manual_seed(7))
   self.assertEqual(sorted(torch.cat(batches).tolist()),list(range(n)))
   sizes=[len(b) for b in batches]
   self.assertLessEqual(max(sizes),64);self.assertLessEqual(max(sizes)-min(sizes),1)

 def test_epoch0_and_earliest_tie_are_valid_selection(self):
  curve=[{'epoch':e,'metrics':{'dev':{'teacher_kl':v}}} for e,v in [(0,.2),(1,.2),(2,.3)]]
  self.assertEqual(earliest_minimum(curve)['epoch'],0)

 def test_nested_levels_keep_whole_components(self):
  rows=[{'group_id':'old','episode_id':'old'}]*548
  for i in range(30):
   for p in range(4):
    rows += [{'group_id':f'new{p}-{i}','episode_id':f'fs1-p{p}-g{i}'}]*17
  levels=levels_for(rows,{'old'},2000)
  self.assertEqual(levels['A'],['old'])
  self.assertTrue(set(levels['A'])<set(levels['B'])<set(levels['C']))
  chosen=[r for r in rows if r['group_id'] in levels['B']]
  self.assertGreaterEqual(len(chosen),2000)
  counts=[len({r['group_id'] for r in chosen if r['episode_id'].startswith(f'fs1-p{p}-')}) for p in range(4)]
  self.assertEqual(len(set(counts)),1)

 def test_missing_profile_and_cross_profile_component_preserve_seed_round(self):
  rows=[{'group_id':'old','episode_id':'old'}]*548
  rows += [{'group_id':'joined','episode_id':f'fs1-p{p}-g0'} for p in (0,1) for _ in range(20)]
  rows += [{'group_id':'p3','episode_id':'fs1-p3-g0'}]*20
  rows += [{'group_id':'later','episode_id':'fs1-p2-g1'}]*20
  levels=levels_for(rows,{'old'},570)
  self.assertEqual(set(levels['B']),{'old','joined','p3'})

 def test_training_decisions_keep_terminal_child_membership(self):
  from jungle_nnue.data.scale_dataset import decisions_from_training_rows,retain_anchor_families
  from jungle_nnue.engine.rules import Position,initial_position
  board=[0]*63;board[3]=1;board[0]=-1
  terminal=Position(tuple(board),-1,20,0).to_dict()
  rs=[{'id':str(i),'parent_id':'parent','episode_id':'game','group_id':'group',
    'position':p,'target_wld':[1.,0.,0.]} for i,p in enumerate([initial_position().to_dict(),terminal])]
  rejected={**rs[0],'id':'other','parent_id':'unselected'}
  retained=retain_anchor_families(rs+[rejected],{'parent'})
  self.assertEqual(retained,rs)
  result=decisions_from_training_rows(retained)[0]
  self.assertEqual(result['children'],['0','1']);self.assertFalse(result['all_children_nonterminal'])

 def test_partial_batch_has_nominal_per_row_gradient_weight(self):
  from jungle_nnue.training import weighted_loss
  full=torch.zeros((4,3),requires_grad=True);partial=torch.zeros((2,3),requires_grad=True)
  q=torch.tensor([[1.,0.,0.]]*4);w=torch.ones(4)
  weighted_loss(full,q,w,batch_mean=True).backward()
  (weighted_loss(partial,q[:2],w[:2],batch_mean=True)*.5).backward()
  self.assertTrue(torch.equal(full.grad[:2],partial.grad))

if __name__=='__main__':unittest.main()
