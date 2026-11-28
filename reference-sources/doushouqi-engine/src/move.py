"""
Move generation for Dou Shou Qi
"""

from typing import List, Tuple, Optional
from .constants import (
    BOARD_COLS, BOARD_ROWS,
    Piece, Side, Terrain, TERRAIN_MAP,
    DEN_POSITIONS, TRAP_POSITIONS, DIRECTIONS,
    RIVER_POSITIONS
)
from .board import Board


class Move:
    def __init__(self, from_row: int, from_col: int, to_row: int, to_col: int):
        self.from_row = from_row
        self.from_col = from_col
        self.to_row = to_row
        self.to_col = to_col
    
    def to_algebraic(self) -> str:
        from_sq = Board.square_to_algebraic(self.from_row, self.from_col)
        to_sq = Board.square_to_algebraic(self.to_row, self.to_col)
        return f"{from_sq}{to_sq}"
    
    @classmethod
    def from_algebraic(cls, s: str) -> 'Move':
        from_sq = s[0:2]
        to_sq = s[2:4]
        from_row, from_col = Board.algebraic_to_square(from_sq)
        to_row, to_col = Board.algebraic_to_square(to_sq)
        return cls(from_row, from_col, to_row, to_col)
    
    def __eq__(self, other) -> bool:
        if not isinstance(other, Move):
            return False
        return (self.from_row == other.from_row and self.from_col == other.from_col and
                self.to_row == other.to_row and self.to_col == other.to_col)
    
    def __hash__(self) -> int:
        return hash((self.from_row, self.from_col, self.to_row, self.to_col))
    
    def __repr__(self) -> str:
        return self.to_algebraic()


class MoveGenerator:
    @staticmethod
    def can_capture(board: Board, attacker: int, attacker_row: int, attacker_col: int,
                    defender: int, defender_row: int, defender_col: int) -> bool:
        if defender == Piece.EMPTY:
            return True
        
        attacker_side = board.get_piece_side(attacker)
        defender_side = board.get_piece_side(defender)
        
        if attacker_side == defender_side:
            return False
        
        attacker_rank = board.get_piece_rank(attacker)
        defender_rank = board.get_piece_rank(defender)
        
        attacker_in_water = board.is_river(attacker_row, attacker_col)
        defender_in_water = board.is_river(defender_row, defender_col)
        
        if attacker_in_water and not defender_in_water:
            if attacker_rank == 1:
                return defender_rank == 8
            return False
        
        if defender_in_water and not attacker_in_water:
            return False
        
        defender_trap_side = None
        for side, traps in TRAP_POSITIONS.items():
            if (defender_row, defender_col) in traps:
                defender_trap_side = side
                break
        
        if defender_trap_side is not None and defender_trap_side != defender_side:
            return True
        
        if attacker_rank == 1 and defender_rank == 8:
            return True
        
        if attacker_rank == 8 and defender_rank == 1:
            return False
        
        return attacker_rank >= defender_rank
    
    @staticmethod
    def can_jump_river(board: Board, piece: int, row: int, col: int, 
                       dr: int, dc: int) -> Optional[Tuple[int, int]]:
        piece_rank = board.get_piece_rank(piece)
        if piece_rank not in [7, 6]:
            return None
        
        if dr != 0 and dc == 0:
            river_cols = [1, 2, 4, 5]
            if col not in river_cols:
                return None
            
            target_row = None
            river_rows = [3, 4, 5]
            
            if dr > 0:
                if row == 2:
                    target_row = 6
                elif row == 3:
                    return None
            else:
                if row == 6:
                    target_row = 2
                elif row == 5:
                    return None
            
            if target_row is None:
                return None
            
            for r in river_rows:
                if board.is_river(r, col):
                    rat_piece = board.get_piece(r, col)
                    if abs(rat_piece) == 1:
                        return None
            
            return (target_row, col)
        
        elif dc != 0 and dr == 0:
            river_rows = [3, 4, 5]
            if row not in river_rows:
                return None
            
            target_col = None
            
            if dc > 0:
                if col == 0:
                    target_col = 3
                elif col == 3:
                    target_col = 6
                elif col in [1, 2, 4, 5, 6]:
                    return None
            else:
                if col == 6:
                    target_col = 3
                elif col == 3:
                    target_col = 0
                elif col in [0, 1, 2, 4, 5]:
                    return None
            
            if target_col is None:
                return None
            
            river_start = min(col, target_col) + 1
            river_end = max(col, target_col)
            
            for c in range(river_start, river_end):
                if board.is_river(row, c):
                    rat_piece = board.get_piece(row, c)
                    if abs(rat_piece) == 1:
                        return None
            
            return (row, target_col)
        
        return None
    
    @staticmethod
    def generate_moves(board: Board) -> List[Move]:
        moves = []
        side = board.side_to_move
        
        for row in range(BOARD_ROWS):
            for col in range(BOARD_COLS):
                piece = board.get_piece(row, col)
                if piece == Piece.EMPTY:
                    continue
                
                piece_side = board.get_piece_side(piece)
                if piece_side != side:
                    continue
                
                piece_rank = board.get_piece_rank(piece)
                
                for dr, dc in DIRECTIONS:
                    new_row = row + dr
                    new_col = col + dc
                    
                    if not (0 <= new_row < BOARD_ROWS and 0 <= new_col < BOARD_COLS):
                        continue
                    
                    target_piece = board.get_piece(new_row, new_col)
                    target_terrain = board.get_terrain(new_row, new_col)
                    
                    if piece_rank in [7, 6]:
                        jump_result = MoveGenerator.can_jump_river(board, piece, row, col, dr, dc)
                        if jump_result:
                            jump_row, jump_col = jump_result
                            jump_piece = board.get_piece(jump_row, jump_col)
                            if MoveGenerator.can_capture(board, piece, row, col, jump_piece, jump_row, jump_col):
                                if not (target_terrain == Terrain.DEN and 
                                        DEN_POSITIONS[side] == (new_row, new_col)):
                                    moves.append(Move(row, col, jump_row, jump_col))
                    
                    if target_terrain == Terrain.RIVER:
                        if piece_rank != 1:
                            continue
                    
                    if target_terrain == Terrain.DEN:
                        if DEN_POSITIONS[side] == (new_row, new_col):
                            continue
                    
                    if MoveGenerator.can_capture(board, piece, row, col, target_piece, new_row, new_col):
                        moves.append(Move(row, col, new_row, new_col))
        
        return moves
    
    @staticmethod
    def make_move(board: Board, move: Move) -> Board:
        new_board = board.copy()
        
        piece = new_board.get_piece(move.from_row, move.from_col)
        
        captured = new_board.get_piece(move.to_row, move.to_col)
        
        piece_rank = new_board.get_piece_rank(piece)
        
        if new_board.is_river(move.from_row, move.from_col):
            new_board.rat_in_water = None
        
        if new_board.is_river(move.to_row, move.to_col) and piece_rank == 1:
            new_board.rat_in_water = new_board.side_to_move
        
        new_board.set_piece(move.from_row, move.from_col, Piece.EMPTY)
        new_board.set_piece(move.to_row, move.to_col, piece)
        
        if new_board.is_den(move.to_row, move.to_col):
            enemy_den = DEN_POSITIONS[-new_board.side_to_move]
            if enemy_den == (move.to_row, move.to_col):
                new_board.game_over = True
                new_board.winner = new_board.side_to_move
                return new_board
        
        new_board.side_to_move = Side.RED if new_board.side_to_move == Side.BLUE else Side.BLUE
        
        opponent_moves = MoveGenerator.generate_moves(new_board)
        if len(opponent_moves) == 0:
            new_board.game_over = True
            new_board.winner = -new_board.side_to_move
        
        return new_board
    
    @staticmethod
    def is_legal_move(board: Board, move: Move) -> bool:
        piece = board.get_piece(move.from_row, move.from_col)
        if piece == Piece.EMPTY:
            return False
        
        piece_side = board.get_piece_side(piece)
        if piece_side != board.side_to_move:
            return False
        
        moves = MoveGenerator.generate_moves(board)
        return move in moves
