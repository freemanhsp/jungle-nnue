"""
Board representation for Dou Shou Qi
"""

from typing import Optional, List, Tuple
from .constants import (
    BOARD_COLS, BOARD_ROWS, BOARD_SIZE,
    Piece, Side, Terrain, TERRAIN_MAP, DEN_POSITIONS,
    PIECE_SYMBOLS, SYMBOL_TO_PIECE, INITIAL_FEN
)


class Board:
    def __init__(self):
        self.squares: List[int] = [Piece.EMPTY] * BOARD_SIZE
        self.side_to_move: int = Side.BLUE
        self.rat_in_water: Optional[int] = None
        self.game_over: bool = False
        self.winner: Optional[int] = None
        
    def copy(self) -> 'Board':
        new_board = Board()
        new_board.squares = self.squares.copy()
        new_board.side_to_move = self.side_to_move
        new_board.rat_in_water = self.rat_in_water
        new_board.game_over = self.game_over
        new_board.winner = self.winner
        return new_board
    
    @staticmethod
    def coord_to_index(row: int, col: int) -> int:
        return row * BOARD_COLS + col
    
    @staticmethod
    def index_to_coord(index: int) -> Tuple[int, int]:
        return index // BOARD_COLS, index % BOARD_COLS
    
    @staticmethod
    def square_to_algebraic(row: int, col: int) -> str:
        return f"{chr(ord('A') + col)}{row + 1}"
    
    @staticmethod
    def algebraic_to_square(s: str) -> Tuple[int, int]:
        col = ord(s[0].upper()) - ord('A')
        row = int(s[1]) - 1
        return row, col
    
    def get_piece(self, row: int, col: int) -> int:
        if 0 <= row < BOARD_ROWS and 0 <= col < BOARD_COLS:
            return self.squares[self.coord_to_index(row, col)]
        return Piece.EMPTY
    
    def set_piece(self, row: int, col: int, piece: int):
        if 0 <= row < BOARD_ROWS and 0 <= col < BOARD_COLS:
            self.squares[self.coord_to_index(row, col)] = piece
    
    def get_terrain(self, row: int, col: int) -> int:
        if 0 <= row < BOARD_ROWS and 0 <= col < BOARD_COLS:
            return TERRAIN_MAP[row][col]
        return Terrain.LAND
    
    def is_river(self, row: int, col: int) -> bool:
        return self.get_terrain(row, col) == Terrain.RIVER
    
    def is_trap(self, row: int, col: int) -> bool:
        return self.get_terrain(row, col) == Terrain.TRAP
    
    def is_den(self, row: int, col: int) -> bool:
        return self.get_terrain(row, col) == Terrain.DEN
    
    def get_piece_side(self, piece: int) -> Optional[int]:
        if piece > 0:
            return Side.BLUE
        elif piece < 0:
            return Side.RED
        return None
    
    def get_piece_rank(self, piece: int) -> int:
        return abs(piece)
    
    def is_friendly(self, piece: int, side: int) -> bool:
        piece_side = self.get_piece_side(piece)
        return piece_side == side
    
    def is_enemy(self, piece: int, side: int) -> bool:
        piece_side = self.get_piece_side(piece)
        return piece_side is not None and piece_side != side
    
    def from_fen(self, fen: str):
        parts = fen.split()
        if len(parts) < 2:
            parts = [fen, 'w', '-', '-']
        
        board_str = parts[0]
        
        self.squares = [Piece.EMPTY] * BOARD_SIZE
        
        row = BOARD_ROWS - 1
        col = 0
        i = 0
        
        while i < len(board_str) and row >= 0:
            char = board_str[i]
            if char == '/':
                row -= 1
                col = 0
            elif char.isdigit():
                col += int(char)
            elif char in SYMBOL_TO_PIECE:
                if col < BOARD_COLS:
                    self.set_piece(row, col, SYMBOL_TO_PIECE[char])
                col += 1
            elif char in ['~', '#', 'X', 'x']:
                col += 1
            i += 1
        
        if len(parts) > 1:
            self.side_to_move = Side.BLUE if parts[1] == 'w' else Side.RED
        
        if len(parts) > 2:
            if parts[2] == 'w':
                self.rat_in_water = Side.BLUE
            elif parts[2] == 'b':
                self.rat_in_water = Side.RED
            else:
                self.rat_in_water = None
    
    def to_fen(self) -> str:
        rows = []
        for row in range(BOARD_ROWS - 1, -1, -1):
            row_str = ""
            empty_count = 0
            for col in range(BOARD_COLS):
                piece = self.get_piece(row, col)
                terrain = self.get_terrain(row, col)
                
                if piece != Piece.EMPTY:
                    if empty_count > 0:
                        row_str += str(empty_count)
                        empty_count = 0
                    row_str += PIECE_SYMBOLS[piece]
                elif terrain == Terrain.RIVER:
                    if empty_count > 0:
                        row_str += str(empty_count)
                        empty_count = 0
                    row_str += '~'
                elif terrain == Terrain.TRAP:
                    if empty_count > 0:
                        row_str += str(empty_count)
                        empty_count = 0
                    row_str += '#'
                elif terrain == Terrain.DEN:
                    if empty_count > 0:
                        row_str += str(empty_count)
                        empty_count = 0
                    row_str += 'X'
                else:
                    empty_count += 1
            
            if empty_count > 0:
                row_str += str(empty_count)
            rows.append(row_str)
        
        board_str = '/'.join(rows)
        
        side_str = 'w' if self.side_to_move == Side.BLUE else 'b'
        
        rat_str = '-'
        if self.rat_in_water == Side.BLUE:
            rat_str = 'w'
        elif self.rat_in_water == Side.RED:
            rat_str = 'b'
        
        return f"{board_str} {side_str} {rat_str} -"
    
    def display(self) -> str:
        result = "  A B C D E F G\n"
        for row in range(BOARD_ROWS - 1, -1, -1):
            result += f"{row + 1} "
            for col in range(BOARD_COLS):
                piece = self.get_piece(row, col)
                if piece != Piece.EMPTY:
                    result += PIECE_SYMBOLS[piece] + " "
                else:
                    terrain = self.get_terrain(row, col)
                    if terrain == Terrain.RIVER:
                        result += "~ "
                    elif terrain == Terrain.TRAP:
                        result += "# "
                    elif terrain == Terrain.DEN:
                        result += "X "
                    else:
                        result += ". "
            result += "\n"
        result += "  A B C D E F G\n"
        return result
    
    def __str__(self) -> str:
        return self.display()
    
    @classmethod
    def from_initial(cls) -> 'Board':
        board = cls()
        board.from_fen(INITIAL_FEN)
        return board
