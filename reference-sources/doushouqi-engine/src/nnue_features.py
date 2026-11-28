"""
NNUE Feature Extractor for Dou Shou Qi

Feature design (HalfKP-style):
- For each piece type (8 types) x each position (63 squares) x each side (2)
- King piece context (who is the strongest piece nearby)
- Additional terrain features

Total input features: ~1000-2000 dimensions (much smaller than chess)
"""

import numpy as np
from typing import Tuple, List
from .constants import (
    BOARD_COLS, BOARD_ROWS, BOARD_SIZE,
    Piece, Side, Terrain, TERRAIN_MAP,
    PIECE_VALUES, PIECE_SYMBOLS
)


class NNUEFeatures:
    NUM_PIECE_TYPES = 8
    NUM_SQUARES = BOARD_ROWS * BOARD_COLS
    NUM_SIDES = 2
    NUM_TERRAIN_TYPES = 4
    
    PIECE_OFFSET = 0
    PIECE_DIMENSION = NUM_PIECE_TYPES * NUM_SQUARES * NUM_SIDES
    
    TERRAIN_OFFSET = PIECE_DIMENSION
    TERRAIN_DIMENSION = NUM_TERRAIN_TYPES * NUM_SQUARES
    
    RELATION_OFFSET = PIECE_DIMENSION + TERRAIN_DIMENSION
    RELATION_DIMENSION = NUM_PIECE_TYPES * NUM_PIECE_TYPES * NUM_SIDES
    
    TOTAL_FEATURES = PIECE_DIMENSION + TERRAIN_DIMENSION + RELATION_DIMENSION
    
    PIECE_TO_INDEX = {
        Piece.ELEPHANT: 0,
        Piece.LION: 1,
        Piece.TIGER: 2,
        Piece.LEOPARD: 3,
        Piece.WOLF: 4,
        Piece.DOG: 5,
        Piece.CAT: 6,
        Piece.RAT: 7,
        Piece.ELEPHANT_RED: 0,
        Piece.LION_RED: 1,
        Piece.TIGER_RED: 2,
        Piece.LEOPARD_RED: 3,
        Piece.WOLF_RED: 4,
        Piece.DOG_RED: 5,
        Piece.CAT_RED: 6,
        Piece.RAT_RED: 7,
    }
    
    @staticmethod
    def piece_feature_index(piece: int, row: int, col: int, side: int) -> int:
        piece_type = NNUEFeatures.PIECE_TO_INDEX.get(piece, 0)
        square_index = row * BOARD_COLS + col
        side_index = 0 if piece > 0 else 1
        return NNUEFeatures.PIECE_OFFSET + piece_type * NNUEFeatures.NUM_SQUARES * NNUEFeatures.NUM_SIDES + side_index * NNUEFeatures.NUM_SQUARES + square_index
    
    @staticmethod
    def terrain_feature_index(terrain: int, row: int, col: int) -> int:
        square_index = row * BOARD_COLS + col
        return NNUEFeatures.TERRAIN_OFFSET + terrain * NNUEFeatures.NUM_SQUARES + square_index
    
    @staticmethod
    def relation_feature_index(attacker_rank: int, defender_rank: int, side: int) -> int:
        attacker_idx = min(attacker_rank, 8) - 1
        defender_idx = min(defender_rank, 8) - 1
        side_idx = 0 if side == Side.BLUE else 1
        return NNUEFeatures.RELATION_OFFSET + attacker_idx * NNUEFeatures.NUM_PIECE_TYPES * NNUEFeatures.NUM_SIDES + defender_idx * NNUEFeatures.NUM_SIDES + side_idx
    
    @staticmethod
    def extract_features(board) -> np.ndarray:
        features = np.zeros(NNUEFeatures.TOTAL_FEATURES, dtype=np.float32)
        
        piece_positions = {Side.BLUE: [], Side.RED: []}
        
        for row in range(BOARD_ROWS):
            for col in range(BOARD_COLS):
                piece = board.get_piece(row, col)
                if piece != Piece.EMPTY:
                    piece_rank = board.get_piece_rank(piece)
                    piece_side = board.get_piece_side(piece)
                    piece_positions[piece_side].append((piece_rank, row, col))
                    
                    idx = NNUEFeatures.piece_feature_index(piece, row, col, piece_side)
                    features[idx] = 1.0
        
        for row in range(BOARD_ROWS):
            for col in range(BOARD_COLS):
                terrain = board.get_terrain(row, col)
                if terrain != Terrain.LAND:
                    idx = NNUEFeatures.terrain_feature_index(terrain, row, col)
                    features[idx] = 1.0
        
        for side in [Side.BLUE, Side.RED]:
            pieces = piece_positions[side]
            pieces.sort(reverse=True)
            
            for i, (rank1, r1, c1) in enumerate(pieces):
                for j, (rank2, r2, c2) in enumerate(pieces):
                    if i < j:
                        distance = abs(r1 - r2) + abs(c1 - c2)
                        if distance <= 3:
                            idx = NNUEFeatures.relation_feature_index(rank1, rank2, side)
                            features[idx] = 1.0
        
        return features
    
    @staticmethod
    def extract_features_sparse(board) -> List[int]:
        active_indices = []
        
        for row in range(BOARD_ROWS):
            for col in range(BOARD_COLS):
                piece = board.get_piece(row, col)
                if piece != Piece.EMPTY:
                    piece_side = board.get_piece_side(piece)
                    idx = NNUEFeatures.piece_feature_index(piece, row, col, piece_side)
                    active_indices.append(idx)
        
        for row in range(BOARD_ROWS):
            for col in range(BOARD_COLS):
                terrain = board.get_terrain(row, col)
                if terrain != Terrain.LAND:
                    idx = NNUEFeatures.terrain_feature_index(terrain, row, col)
                    active_indices.append(idx)
        
        return active_indices
    
    @staticmethod
    def get_input_dimension() -> int:
        return NNUEFeatures.TOTAL_FEATURES


class NNUEHalfKP:
    NUM_PIECES = 8
    NUM_SQUARES = BOARD_ROWS * BOARD_COLS
    NUM_SIDES = 2
    
    INPUT_DIM = NUM_PIECES * NUM_SQUARES * NUM_SIDES + NUM_SQUARES * 4
    
    @staticmethod
    def get_features(board) -> Tuple[np.ndarray, np.ndarray]:
        features_our = np.zeros(NNUEHalfKP.INPUT_DIM, dtype=np.float32)
        features_opp = np.zeros(NNUEHalfKP.INPUT_DIM, dtype=np.float32)
        
        side = board.side_to_move
        
        for row in range(BOARD_ROWS):
            for col in range(BOARD_COLS):
                piece = board.get_piece(row, col)
                if piece == Piece.EMPTY:
                    continue
                
                piece_rank = board.get_piece_rank(piece)
                piece_side = board.get_piece_side(piece)
                
                piece_idx = piece_rank - 1
                square_idx = row * BOARD_COLS + col
                
                if (piece_side == side) == (side == Side.BLUE):
                    idx = piece_idx * NNUEHalfKP.NUM_SQUARES * NNUEHalfKP.NUM_SIDES + square_idx
                    features_our[idx] = 1.0
                else:
                    idx = piece_idx * NNUEHalfKP.NUM_SQUARES * NNUEHalfKP.NUM_SIDES + (NNUEHalfKP.NUM_SQUARES - 1 - square_idx)
                    features_opp[idx] = 1.0
                
                terrain = board.get_terrain(row, col)
                terrain_offset = NNUEHalfKP.NUM_PIECES * NNUEHalfKP.NUM_SQUARES * NNUEHalfKP.NUM_SIDES
                terrain_idx = terrain_offset + terrain * NNUEHalfKP.NUM_SQUARES + square_idx
                features_our[terrain_idx] = 1.0
        
        return features_our, features_opp
    
    @staticmethod
    def get_active_features(board) -> Tuple[List[int], List[int]]:
        our_features = []
        opp_features = []
        
        side = board.side_to_move
        
        for row in range(BOARD_ROWS):
            for col in range(BOARD_COLS):
                piece = board.get_piece(row, col)
                if piece == Piece.EMPTY:
                    continue
                
                piece_rank = board.get_piece_rank(piece)
                piece_side = board.get_piece_side(piece)
                
                piece_idx = piece_rank - 1
                square_idx = row * BOARD_COLS + col
                
                if piece_side == side:
                    idx = piece_idx * NNUEHalfKP.NUM_SQUARES * NNUEHalfKP.NUM_SIDES + square_idx
                    our_features.append(idx)
                else:
                    mirror_square = (BOARD_ROWS - 1 - row) * BOARD_COLS + col
                    idx = piece_idx * NNUEHalfKP.NUM_SQUARES * NNUEHalfKP.NUM_SIDES + mirror_square
                    opp_features.append(idx)
        
        return our_features, opp_features
