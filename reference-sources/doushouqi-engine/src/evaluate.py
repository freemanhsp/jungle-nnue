"""
Evaluation function for Dou Shou Qi

Supports both hand-crafted evaluation and NNUE neural network evaluation.
"""

import os
from typing import Dict, Optional
from .constants import (
    BOARD_COLS, BOARD_ROWS,
    Piece, Side, PIECE_VALUES, DEN_POSITIONS, TERRAIN_MAP, Terrain
)
from .board import Board


_nnue_instance: Optional['NNUE'] = None
_nnue_loaded: bool = False


def get_nnue() -> Optional['NNUE']:
    global _nnue_instance, _nnue_loaded
    
    if _nnue_loaded:
        return _nnue_instance
    
    _nnue_loaded = True
    
    try:
        from .nnue import NNUE
        nnue = NNUE()
        
        possible_paths = [
            "models/nnue_quantized.bin",
            "nnue_quantized.bin",
            os.path.join(os.path.dirname(__file__), "..", "models", "nnue_quantized.bin"),
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                nnue.load(path)
                _nnue_instance = nnue
                print(f"info string NNUE loaded from {path}")
                break
    except Exception as e:
        print(f"info string NNUE not available: {e}")
    
    return _nnue_instance


POSITION_TABLES: Dict[int, list] = {
    Piece.ELEPHANT: [
        [0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0]
    ],
    Piece.LION: [
        [0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0]
    ],
    Piece.TIGER: [
        [0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0]
    ],
    Piece.LEOPARD: [
        [0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0]
    ],
    Piece.WOLF: [
        [0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0]
    ],
    Piece.DOG: [
        [0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0]
    ],
    Piece.CAT: [
        [0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0]
    ],
    Piece.RAT: [
        [0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0]
    ],
}


class Evaluator:
    MATERIAL_WEIGHT = 1.0
    POSITION_WEIGHT = 0.5
    MOBILITY_WEIGHT = 10
    DEN_THREAT_WEIGHT = 100
    TRAP_CONTROL_WEIGHT = 50
    
    USE_NNUE = True
    NNUE_WEIGHT = 0.7
    
    @staticmethod
    def evaluate(board: Board, use_nnue: Optional[bool] = None) -> int:
        if board.game_over:
            if board.winner == Side.BLUE:
                return 100000
            elif board.winner == Side.RED:
                return -100000
            return 0
        
        use_nnue_flag = use_nnue if use_nnue is not None else Evaluator.USE_NNUE
        
        if use_nnue_flag:
            nnue = get_nnue()
            if nnue is not None:
                nnue_score = nnue.evaluate_fast(board)
                hand_score = Evaluator.evaluate_handcrafted(board)
                return int(nnue_score * Evaluator.NNUE_WEIGHT + hand_score * (1 - Evaluator.NNUE_WEIGHT))
        
        return Evaluator.evaluate_handcrafted(board)
    
    @staticmethod
    def evaluate_handcrafted(board: Board) -> int:
        score = 0
        
        score += Evaluator.evaluate_material(board)
        score += Evaluator.evaluate_position(board)
        score += Evaluator.evaluate_den_threat(board)
        score += Evaluator.evaluate_trap_control(board)
        
        return score
    
    @staticmethod
    def evaluate_material(board: Board) -> int:
        score = 0
        for row in range(BOARD_ROWS):
            for col in range(BOARD_COLS):
                piece = board.get_piece(row, col)
                if piece != Piece.EMPTY:
                    value = PIECE_VALUES.get(piece, 0)
                    score += value
        return score
    
    @staticmethod
    def evaluate_position(board: Board) -> int:
        score = 0
        for row in range(BOARD_ROWS):
            for col in range(BOARD_COLS):
                piece = board.get_piece(row, col)
                if piece == Piece.EMPTY:
                    continue
                
                piece_rank = board.get_piece_rank(piece)
                piece_side = board.get_piece_side(piece)
                
                if piece_side == Side.BLUE:
                    enemy_den = DEN_POSITIONS[Side.RED]
                    distance = abs(enemy_den[0] - row) + abs(enemy_den[1] - col)
                    position_score = (BOARD_ROWS + BOARD_COLS - distance) * piece_rank * 2
                    score += position_score
                else:
                    enemy_den = DEN_POSITIONS[Side.BLUE]
                    distance = abs(enemy_den[0] - row) + abs(enemy_den[1] - col)
                    position_score = (BOARD_ROWS + BOARD_COLS - distance) * piece_rank * 2
                    score -= position_score
        
        return score
    
    @staticmethod
    def evaluate_den_threat(board: Board) -> int:
        score = 0
        
        for side in [Side.BLUE, Side.RED]:
            enemy_side = Side.RED if side == Side.BLUE else Side.BLUE
            enemy_den = DEN_POSITIONS[enemy_side]
            
            min_distance = BOARD_ROWS + BOARD_COLS
            
            for row in range(BOARD_ROWS):
                for col in range(BOARD_COLS):
                    piece = board.get_piece(row, col)
                    if piece != Piece.EMPTY and board.get_piece_side(piece) == side:
                        distance = abs(enemy_den[0] - row) + abs(enemy_den[1] - col)
                        min_distance = min(min_distance, distance)
            
            threat_score = (BOARD_ROWS + BOARD_COLS - min_distance) * Evaluator.DEN_THREAT_WEIGHT
            if side == Side.BLUE:
                score += threat_score
            else:
                score -= threat_score
        
        return score
    
    @staticmethod
    def evaluate_trap_control(board: Board) -> int:
        score = 0
        
        from .constants import TRAP_POSITIONS
        
        for side, traps in TRAP_POSITIONS.items():
            enemy_side = Side.RED if side == Side.BLUE else Side.BLUE
            
            for trap_row, trap_col in traps:
                adjacent_enemies = 0
                adjacent_friends = 0
                
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if dr == 0 and dc == 0:
                            continue
                        adj_row = trap_row + dr
                        adj_col = trap_col + dc
                        if 0 <= adj_row < BOARD_ROWS and 0 <= adj_col < BOARD_COLS:
                            adj_piece = board.get_piece(adj_row, adj_col)
                            if adj_piece != Piece.EMPTY:
                                adj_side = board.get_piece_side(adj_piece)
                                if adj_side == enemy_side:
                                    adjacent_enemies += 1
                                elif adj_side == side:
                                    adjacent_friends += 1
                
                if adjacent_enemies > 0 and adjacent_friends == 0:
                    trap_control = adjacent_enemies * Evaluator.TRAP_CONTROL_WEIGHT
                    if side == Side.BLUE:
                        score -= trap_control
                    else:
                        score += trap_control
        
        return score
    
    @staticmethod
    def evaluate_mobility(board: Board) -> int:
        from .move import MoveGenerator
        
        score = 0
        
        current_moves = len(MoveGenerator.generate_moves(board))
        
        temp_board = board.copy()
        temp_board.side_to_move = Side.RED if board.side_to_move == Side.BLUE else Side.BLUE
        opponent_moves = len(MoveGenerator.generate_moves(temp_board))
        
        if board.side_to_move == Side.BLUE:
            score += current_moves * Evaluator.MOBILITY_WEIGHT
            score -= opponent_moves * Evaluator.MOBILITY_WEIGHT
        else:
            score -= current_moves * Evaluator.MOBILITY_WEIGHT
            score += opponent_moves * Evaluator.MOBILITY_WEIGHT
        
        return score