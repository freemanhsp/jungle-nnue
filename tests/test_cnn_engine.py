"""New frozen CNN adapter coordinates/utility and common-depth failure handling."""
import math
import time
import unittest
from unittest.mock import patch
import torch
from jungle_nnue.engine.cnn import FrozenCNN
from jungle_nnue.engine.cnn_match import play_game
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import Position,initial_position
from jungle_nnue.engine.search import SearchResult
from jungle_nnue.paired_training import ValueCNN,CNN_SCHEMA


class CNNEngineTests(unittest.TestCase):
    def test_white_input_coordinates_and_WLD_utility(self):
        torch.set_num_threads(1)
        model=ValueCNN({'input':'cnn','hidden':64,'schema':CNN_SCHEMA})
        with torch.no_grad():
            for p in model.parameters():p.zero_()
            model.output.bias.copy_(torch.tensor([math.log(2),0.,0.]))
        cnn=FrozenCNN(model);board=[0]*63;board[8]=-1;board[54]=8
        p=Position(tuple(board),side=-1,ply=19,no_capture=7)
        spatial,context=cnn.encode(p)
        self.assertEqual(spatial[0,0,7,1],1) # y flips, x remains1
        self.assertEqual(spatial[0,15,1,5],1) # enemy elephant, x remains5
        self.assertEqual(spatial[0,17,8,3],1)
        self.assertEqual(spatial[0,21].sum(),12)
        self.assertEqual(context.shape,(1,17))
        self.assertAlmostEqual(cnn(p),.25,places=7)

    def test_common_depth_interrupt_does_not_play_fallback(self):
        opening=Game(initial_position()).to_dict()
        result=SearchResult(None,None,0,12,0,.1,'time_budget',())
        with patch('jungle_nnue.engine.cnn_match.search',return_value=result):
            record,nodes=play_game(opening,'a','b',{'a':lambda p:0,'b':lambda p:0},
                                   {'max_depth':4,'max_nodes':100,'time_limit':1},time.perf_counter()+10,100)
        self.assertFalse(record['complete']);self.assertEqual(record['log']['moves'],[])
        self.assertEqual(record['rejected_search']['search']['nodes'],12);self.assertEqual(nodes,12)


if __name__=='__main__':unittest.main()
