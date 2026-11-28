"""
Tests for evaluate module
"""

import pytest
from src.board import Board
from src.evaluate import Evaluator
from src.constants import INITIAL_FEN, Piece, Side


class TestEvaluator:
    def test_evaluate_initial_position(self):
        board = Board.from_initial()
        score = Evaluator.evaluate(board)
        
        assert isinstance(score, int)
    
    def test_material_evaluation(self):
        board = Board()
        board.from_fen("L.#X#.T/.D.#.C./R.P.W.E/.~~.~~./.~~.~~./.~~.~~./e.w.p.r/.c.#.d./t.#x#.l w - -")
        
        material = Evaluator.evaluate_material(board)
        
        assert material == 0
    
    def test_position_evaluation(self):
        board = Board()
        board.from_fen("L.#X#.T/.D.#.C./E.P.W.E/.~~.~~./.~~.~~./.~~.~~./e.w.p.r/.c.#.d./t.#x#.l w - -")
        
        position_score = Evaluator.evaluate_position(board)
        
        assert position_score != 0
    
    def test_win_evaluation(self):
        board = Board()
        board.game_over = True
        board.winner = Side.BLUE
        
        score = Evaluator.evaluate(board)
        assert score > 0
        
        board.winner = Side.RED
        score = Evaluator.evaluate(board)
        assert score < 0
