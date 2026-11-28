"""
Tests for board module
"""

import pytest
from src.board import Board
from src.constants import INITIAL_FEN, Piece, Side, Terrain


class TestBoard:
    def test_initial_board(self):
        board = Board.from_initial()
        assert board is not None
    
    def test_fen_parsing(self):
        board = Board()
        board.from_fen(INITIAL_FEN)
        
        assert board.get_piece(8, 0) == Piece.LION
        assert board.get_piece(8, 3) == Piece.EMPTY
        assert board.get_piece(6, 0) == Piece.RAT
        assert board.get_piece(0, 0) == Piece.TIGER_RED
        assert board.get_piece(0, 6) == Piece.LION_RED
        assert board.get_piece(2, 6) == Piece.RAT_RED
    
    def test_fen_generation(self):
        board = Board.from_initial()
        fen = board.to_fen()
        assert "L" in fen
        assert "w" in fen or "b" in fen
    
    def test_terrain(self):
        board = Board.from_initial()
        
        assert board.is_river(3, 1) == True
        assert board.is_river(3, 2) == True
        assert board.is_river(4, 1) == True
        assert board.is_river(0, 0) == False
        
        assert board.is_trap(8, 2) == True
        assert board.is_trap(0, 2) == True
        
        assert board.is_den(8, 3) == True
        assert board.is_den(0, 3) == True
    
    def test_side_to_move(self):
        board = Board.from_initial()
        assert board.side_to_move == Side.BLUE
    
    def test_copy(self):
        board1 = Board.from_initial()
        board2 = board1.copy()
        
        assert board1.squares == board2.squares
        assert board1.side_to_move == board2.side_to_move
        
        board1.set_piece(0, 0, Piece.ELEPHANT)
        assert board1.get_piece(0, 0) == Piece.ELEPHANT
        assert board2.get_piece(0, 0) == Piece.TIGER_RED
    
    def test_coord_conversion(self):
        assert Board.coord_to_index(0, 0) == 0
        assert Board.coord_to_index(0, 6) == 6
        assert Board.coord_to_index(8, 0) == 56
        assert Board.coord_to_index(8, 6) == 62
        
        assert Board.index_to_coord(0) == (0, 0)
        assert Board.index_to_coord(6) == (0, 6)
        assert Board.index_to_coord(56) == (8, 0)
        assert Board.index_to_coord(62) == (8, 6)
    
    def test_algebraic_conversion(self):
        assert Board.square_to_algebraic(0, 0) == "A1"
        assert Board.square_to_algebraic(0, 6) == "G1"
        assert Board.square_to_algebraic(8, 0) == "A9"
        assert Board.square_to_algebraic(8, 6) == "G9"
        
        assert Board.algebraic_to_square("A1") == (0, 0)
        assert Board.algebraic_to_square("G1") == (0, 6)
        assert Board.algebraic_to_square("A9") == (8, 0)
        assert Board.algebraic_to_square("G9") == (8, 6)
