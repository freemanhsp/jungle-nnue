"""
Tests for search module
"""

import pytest
from src.board import Board
from src.search import Searcher, Engine
from src.constants import INITIAL_FEN


class TestSearcher:
    def test_search_initial_position(self):
        board = Board.from_initial()
        searcher = Searcher()
        
        move, score = searcher.search(board, depth=2)
        
        assert move is not None
    
    def test_search_returns_valid_move(self):
        board = Board.from_initial()
        searcher = Searcher()
        
        move, score = searcher.search(board, depth=3)
        
        assert move is not None
    
    def test_nodes_searched(self):
        board = Board.from_initial()
        searcher = Searcher()
        
        searcher.search(board, depth=2)
        
        assert searcher.nodes_searched > 0


class TestEngine:
    def test_engine_initialization(self):
        engine = Engine()
        assert engine is not None
    
    def test_engine_set_position(self):
        engine = Engine()
        engine.set_position()
        
        assert engine.board is not None
    
    def test_engine_make_move(self):
        engine = Engine()
        engine.set_position()
        
        move, _ = engine.go(depth=2)
        
        assert move is not None
        
        engine.make_move(move)
    
    def test_engine_go(self):
        engine = Engine()
        engine.set_position()
        
        move, score = engine.go(depth=2)
        
        assert move is not None or engine.board.game_over
    
    def test_engine_time_limit(self):
        engine = Engine()
        engine.set_position()
        
        move, score = engine.go(time_limit=0.1)
        
        assert move is not None or engine.board.game_over
