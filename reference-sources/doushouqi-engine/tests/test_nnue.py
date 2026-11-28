"""
Tests for NNUE module
"""

import pytest
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.nnue import NNUE
from src.nnue_features import NNUEFeatures, NNUEHalfKP
from src.board import Board
from src.constants import INITIAL_FEN, Piece, Side


class TestNNUEFeatures:
    def test_feature_dimensions(self):
        assert NNUEFeatures.TOTAL_FEATURES > 0
        assert NNUEFeatures.TOTAL_FEATURES == NNUEFeatures.PIECE_DIMENSION + NNUEFeatures.TERRAIN_DIMENSION + NNUEFeatures.RELATION_DIMENSION
    
    def test_extract_features(self):
        board = Board.from_initial()
        features = NNUEFeatures.extract_features(board)
        
        assert features.shape == (NNUEFeatures.TOTAL_FEATURES,)
        assert features.dtype == np.float32
        
        active_count = np.sum(features > 0)
        assert active_count > 0
    
    def test_halfkp_features(self):
        board = Board.from_initial()
        features_our, features_opp = NNUEHalfKP.get_features(board)
        
        assert features_our.shape == (NNUEHalfKP.INPUT_DIM,)
        assert features_opp.shape == (NNUEHalfKP.INPUT_DIM,)
    
    def test_active_features(self):
        board = Board.from_initial()
        our_features, opp_features = NNUEHalfKP.get_active_features(board)
        
        assert len(our_features) > 0
        assert len(opp_features) > 0
        
        for idx in our_features:
            assert 0 <= idx < NNUEHalfKP.INPUT_DIM


class TestNNUE:
    def test_nnue_creation(self):
        nnue = NNUE()
        assert nnue is not None
    
    def test_random_initialization(self):
        nnue = NNUE()
        nnue.initialize_random()
        
        assert nnue._initialized
        assert nnue.w1_our.shape == (NNUE.INPUT_DIM, NNUE.HIDDEN1_DIM)
        assert nnue.w1_opp.shape == (NNUE.INPUT_DIM, NNUE.HIDDEN1_DIM)
    
    def test_forward_pass(self):
        nnue = NNUE()
        nnue.initialize_random()
        
        features_our = np.zeros(NNUEHalfKP.INPUT_DIM, dtype=np.float32)
        features_opp = np.zeros(NNUEHalfKP.INPUT_DIM, dtype=np.float32)
        
        features_our[0] = 1.0
        features_opp[0] = 1.0
        
        score = nnue.forward(features_our, features_opp)
        
        assert isinstance(score, int)
    
    def test_fast_forward(self):
        nnue = NNUE()
        nnue.initialize_random()
        
        active_our = [0, 10, 20]
        active_opp = [5, 15, 25]
        
        score = nnue.forward_fast(active_our, active_opp)
        
        assert isinstance(score, int)
    
    def test_evaluate_position(self):
        nnue = NNUE()
        nnue.initialize_random()
        
        board = Board.from_initial()
        score = nnue.evaluate_fast(board)
        
        assert isinstance(score, int)
    
    def test_save_and_load(self):
        nnue1 = NNUE()
        nnue1.initialize_random(seed=42)
        
        test_file = "test_nnue_weights.bin"
        
        try:
            nnue1.save(test_file)
            
            assert os.path.exists(test_file)
            
            nnue2 = NNUE()
            nnue2.load(test_file)
            
            assert nnue2._initialized
            
            board = Board.from_initial()
            score1 = nnue1.evaluate_fast(board)
            score2 = nnue2.evaluate_fast(board)
            
            assert score1 == score2
        finally:
            if os.path.exists(test_file):
                os.remove(test_file)
    
    def test_different_positions(self):
        nnue = NNUE()
        nnue.initialize_random(seed=123)
        
        board1 = Board.from_initial()
        
        board2 = Board()
        board2.from_fen("L.#X#.T/.D.#.C./R.P.W.E/.~~.~~./.~~.~~./.~~.~~./e.w.p.r/.c.#.d./t.#x#.l w - -")
        
        from src.move import MoveGenerator
        moves = MoveGenerator.generate_moves(board2)
        if moves:
            board2 = MoveGenerator.make_move(board2, moves[0])
        
        score1 = nnue.evaluate_fast(board1)
        score2 = nnue.evaluate_fast(board2)
        
        assert isinstance(score1, int)
        assert isinstance(score2, int)
