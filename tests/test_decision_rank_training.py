import unittest
import torch
from jungle_nnue.decision_rank_training import pair_loss


class RankingGradientTests(unittest.TestCase):
    def test_child_probability_gradient_moves_towards_teacher_parent_order(self):
        logits=torch.tensor([[3.,0.,0.],[0.,3.,0.]],requires_grad=True)
        probabilities=logits.softmax(1);before=float(((probabilities[0,1]-probabilities[0,0])-(probabilities[1,1]-probabilities[1,0])).detach())
        loss=pair_loss(probabilities,[0],[1],torch.tensor([1.]),.1);loss.backward()
        with torch.no_grad():after=(logits-.01*logits.grad).softmax(1)
        difference=float((after[0,1]-after[0,0])-(after[1,1]-after[1,0]))
        self.assertGreater(difference,before)

if __name__=='__main__':unittest.main()
