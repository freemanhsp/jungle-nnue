import unittest
from jungle_nnue.leaf_transfer_preflight import oracle_edges


class IndependentRelationshipOracle(unittest.TestCase):
    def test_friendly_rank_is_ignored_but_enemy_rank_is_used(self):
        board = [0]*63; board[0]=1; board[1]=8; board[7]=-8
        edges = oracle_edges(board)
        self.assertIn((0,1,0,0,8,1), edges)
        self.assertIn((0,1,0,1,8,7), edges)
        self.assertIn((0,8,1,0,1,0), edges)

    def test_occupied_water_boundary_and_jump_blocker_remain(self):
        board = [0]*63; board[22]=1; board[21]=2
        self.assertNotIn((0,1,22,0,2,21), oracle_edges(board))
        board = [0]*63; board[21]=6; board[24]=8
        self.assertIn((0,6,21,0,8,24), oracle_edges(board))
        board[22]=-1
        self.assertNotIn((0,6,21,0,8,24), oracle_edges(board))
