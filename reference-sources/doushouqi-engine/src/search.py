"""
Alpha-Beta search for Dou Shou Qi
"""

import time
from typing import Optional, Tuple, List, Dict
from .constants import BOARD_SIZE, Piece, Side
from .board import Board
from .move import Move, MoveGenerator
from .evaluate import Evaluator


class TranspositionTable:
    def __init__(self, size: int = 100000):
        self.size = size
        self.table: Dict[int, Tuple[int, int, Optional[Move]]] = {}
    
    def store(self, hash_key: int, depth: int, score: int, best_move: Optional[Move]):
        self.table[hash_key % self.size] = (depth, score, best_move)
    
    def lookup(self, hash_key: int) -> Optional[Tuple[int, int, Optional[Move]]]:
        return self.table.get(hash_key % self.size)
    
    def clear(self):
        self.table.clear()


class Searcher:
    INFINITY = 1000000
    MAX_DEPTH = 20
    
    def __init__(self):
        self.tt = TranspositionTable()
        self.nodes_searched = 0
        self.start_time = 0
        self.time_limit = 0
        self.stop_search = False
        self.best_move: Optional[Move] = None
        self.score = 0
    
    def search(self, board: Board, depth: int, time_limit: float = 0) -> Tuple[Optional[Move], int]:
        self.nodes_searched = 0
        self.start_time = time.time()
        self.time_limit = time_limit
        self.stop_search = False
        self.best_move = None
        self.score = 0
        
        if time_limit > 0:
            depth = self.MAX_DEPTH
        
        for d in range(1, depth + 1):
            if self.stop_search:
                break
            
            score, move = self.alpha_beta(board, d, -self.INFINITY, self.INFINITY, True)
            
            if not self.stop_search and move:
                self.best_move = move
                self.score = score
            
            if time_limit > 0:
                elapsed = time.time() - self.start_time
                if elapsed > time_limit:
                    break
        
        return self.best_move, self.score
    
    def alpha_beta(self, board: Board, depth: int, alpha: int, beta: int, 
                   maximizing: bool) -> Tuple[int, Optional[Move]]:
        self.nodes_searched += 1
        
        if self.time_limit > 0:
            if time.time() - self.start_time > self.time_limit:
                self.stop_search = True
                return 0, None
        
        if board.game_over:
            if board.winner == Side.BLUE:
                return self.INFINITY - depth, None
            elif board.winner == Side.RED:
                return -self.INFINITY + depth, None
            return 0, None
        
        if depth == 0:
            return Evaluator.evaluate(board), None
        
        moves = MoveGenerator.generate_moves(board)
        
        if not moves:
            if board.side_to_move == Side.BLUE:
                return -self.INFINITY + depth, None
            else:
                return self.INFINITY - depth, None
        
        moves = self.order_moves(board, moves)
        
        best_move = moves[0] if moves else None
        
        if maximizing:
            max_score = -self.INFINITY
            for move in moves:
                if self.stop_search:
                    break
                
                new_board = MoveGenerator.make_move(board, move)
                score, _ = self.alpha_beta(new_board, depth - 1, alpha, beta, False)
                
                if score > max_score:
                    max_score = score
                    best_move = move
                
                alpha = max(alpha, score)
                if beta <= alpha:
                    break
            
            return max_score, best_move
        else:
            min_score = self.INFINITY
            for move in moves:
                if self.stop_search:
                    break
                
                new_board = MoveGenerator.make_move(board, move)
                score, _ = self.alpha_beta(new_board, depth - 1, alpha, beta, True)
                
                if score < min_score:
                    min_score = score
                    best_move = move
                
                beta = min(beta, score)
                if beta <= alpha:
                    break
            
            return min_score, best_move
    
    def order_moves(self, board: Board, moves: List[Move]) -> List[Move]:
        scored_moves = []
        
        for move in moves:
            score = 0
            
            target = board.get_piece(move.to_row, move.to_col)
            if target != Piece.EMPTY:
                score += 1000 + abs(PIECE_VALUES.get(target, 0))
            
            if board.is_den(move.to_row, move.to_col):
                score += 5000
            
            scored_moves.append((score, move))
        
        scored_moves.sort(key=lambda x: -x[0])
        return [m for _, m in scored_moves]


PIECE_VALUES = {
    Piece.ELEPHANT: 1000,
    Piece.LION: 900,
    Piece.TIGER: 800,
    Piece.LEOPARD: 700,
    Piece.WOLF: 600,
    Piece.DOG: 500,
    Piece.CAT: 400,
    Piece.RAT: 100,
    Piece.ELEPHANT_RED: 1000,
    Piece.LION_RED: 900,
    Piece.TIGER_RED: 800,
    Piece.LEOPARD_RED: 700,
    Piece.WOLF_RED: 600,
    Piece.DOG_RED: 500,
    Piece.CAT_RED: 400,
    Piece.RAT_RED: 100,
}


class Engine:
    def __init__(self):
        self.board = Board()
        self.searcher = Searcher()
        self.depth = 6
    
    def set_position(self, fen: Optional[str] = None):
        if fen:
            self.board.from_fen(fen)
        else:
            self.board = Board.from_initial()
    
    def make_move(self, move_str: str):
        move = Move.from_algebraic(move_str)
        if MoveGenerator.is_legal_move(self.board, move):
            self.board = MoveGenerator.make_move(self.board, move)
    
    def go(self, depth: Optional[int] = None, time_limit: float = 0) -> Tuple[Optional[str], int]:
        search_depth = depth if depth else self.depth
        move, score = self.searcher.search(self.board, search_depth, time_limit)
        
        if move:
            return move.to_algebraic(), score
        return None, 0
    
    def evaluate_position(self) -> int:
        return Evaluator.evaluate(self.board)
    
    def display(self) -> str:
        return str(self.board)