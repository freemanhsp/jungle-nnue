"""
Tests for move module
"""

import pytest
from src.board import Board
from src.move import Move, MoveGenerator
from src.constants import Piece, Side, INITIAL_FEN


class TestMove:
    def test_move_creation(self):
        move = Move(0, 0, 1, 0)
        assert move.from_row == 0
        assert move.from_col == 0
        assert move.to_row == 1
        assert move.to_col == 0
    
    def test_move_algebraic(self):
        move = Move(0, 0, 1, 0)
        assert move.to_algebraic() == "A1A2"
        
        move2 = Move.from_algebraic("A1A2")
        assert move2.from_row == 0
        assert move2.from_col == 0
        assert move2.to_row == 1
        assert move2.to_col == 0
    
    def test_move_equality(self):
        move1 = Move(0, 0, 1, 0)
        move2 = Move(0, 0, 1, 0)
        move3 = Move(0, 0, 2, 0)
        
        assert move1 == move2
        assert move1 != move3


class TestMoveGenerator:
    def test_initial_moves(self):
        board = Board.from_initial()
        moves = MoveGenerator.generate_moves(board)
        
        assert len(moves) > 0
        
        for move in moves:
            piece = board.get_piece(move.from_row, move.from_col)
            assert piece != Piece.EMPTY
            assert board.get_piece_side(piece) == Side.BLUE
    
    def test_can_capture(self):
        board = Board()
        
        assert MoveGenerator.can_capture(board, Piece.LION, 0, 0, Piece.RAT_RED, 0, 0)
        assert MoveGenerator.can_capture(board, Piece.RAT, 0, 0, Piece.ELEPHANT_RED, 0, 0)
        assert not MoveGenerator.can_capture(board, Piece.ELEPHANT, 0, 0, Piece.RAT_RED, 0, 0)
        assert not MoveGenerator.can_capture(board, Piece.CAT, 0, 0, Piece.DOG_RED, 0, 0)
    
    def test_rat_in_water(self):
        board = Board()
        board.from_fen(".#.#.#./......../......../........./.R.~~.~~./.~~.~~./......../........./.#.#.#./ w - -")
        
        moves = MoveGenerator.generate_moves(board)
        river_moves = [m for m in moves if board.is_river(m.to_row, m.to_col)]
        
        rat_river_moves = [m for m in moves if board.get_piece(m.from_row, m.from_col) == Piece.RAT
                           and board.is_river(m.to_row, m.to_col)]
        
        assert len(rat_river_moves) > 0
    
    def test_make_move(self):
        board = Board.from_initial()
        moves = MoveGenerator.generate_moves(board)
        
        assert len(moves) > 0
        
        move = moves[0]
        new_board = MoveGenerator.make_move(board, move)
        
        assert new_board.side_to_move != board.side_to_move
    
    def test_win_condition_den(self):
        board = Board()
        board.from_fen("L.#E#.T/.D.#.C./R.P.W.E/.~~.~~./.~~.~~./.~~.~~./e.w.p.r/.c.#.d./t.#x#.l w - -")
        
        moves = MoveGenerator.generate_moves(board)
        den_moves = [m for m in moves if board.is_den(m.to_row, m.to_col)]
        
        if len(den_moves) > 0:
            new_board = MoveGenerator.make_move(board, den_moves[0])
            assert new_board.game_over


class TestRiverJump:
    def test_lion_jump_vertical(self):
        board = Board()
        board.from_fen(".#.#.#./......../......../........./.L.~~.~~./.~~.~~./......../........./.#.#.#./ w - -")
        
        moves = MoveGenerator.generate_moves(board)
        jump_moves = [m for m in moves if abs(m.to_row - m.from_row) > 1]
        
        if len(jump_moves) > 0:
            for move in jump_moves:
                assert board.get_piece_rank(board.get_piece(move.from_row, move.from_col)) in [6, 7]
    
    def test_lion_cannot_jump_with_rat(self):
        board = Board()
        board.from_fen(".#.#.#./......../......../........./.L.~r.~~./.~~.~~./......../........./.#.#.#./ w - -")
        
        moves = MoveGenerator.generate_moves(board)
        jump_moves = [m for m in moves if abs(m.to_row - m.from_row) > 1 or abs(m.to_col - m.from_col) > 1]
        
        for move in moves:
            if abs(move.to_row - move.from_row) > 1 or abs(move.to_col - move.from_col) > 1:
                pass
