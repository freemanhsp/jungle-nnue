"""
Self-play data generator for NNUE training

Generates training data through self-play games.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import random
from typing import List, Tuple
import time

from src.board import Board
from src.move import MoveGenerator
from src.evaluate import Evaluator
from src.constants import Piece, Side


class SelfPlayGenerator:
    def __init__(self, max_moves: int = 200, exploration_rate: float = 0.1):
        self.max_moves = max_moves
        self.exploration_rate = exploration_rate
    
    def generate_game(self) -> Tuple[List[np.ndarray], List[np.ndarray], List[int], int]:
        board = Board.from_initial()
        
        features_our_list = []
        features_opp_list = []
        scores_list = []
        
        move_count = 0
        game_result = 0
        
        from src.nnue_features import NNUEHalfKP
        
        while move_count < self.max_moves and not board.game_over:
            moves = MoveGenerator.generate_moves(board)
            
            if len(moves) == 0:
                if board.side_to_move == Side.BLUE:
                    game_result = -1
                else:
                    game_result = 1
                break
            
            if random.random() < self.exploration_rate:
                move = random.choice(moves)
            else:
                move = self._select_move(board, moves)
            
            features_our, features_opp = NNUEHalfKP.get_features(board)
            
            if board.side_to_move == Side.BLUE:
                score = Evaluator.evaluate(board)
            else:
                score = -Evaluator.evaluate(board)
            
            features_our_list.append(features_our)
            features_opp_list.append(features_opp)
            scores_list.append(score)
            
            board = MoveGenerator.make_move(board, move)
            move_count += 1
            
            if board.game_over:
                if board.winner == Side.BLUE:
                    game_result = 1
                elif board.winner == Side.RED:
                    game_result = -1
                else:
                    game_result = 0
        
        if game_result != 0:
            scores_list = self._add_game_result(scores_list, game_result)
        
        return features_our_list, features_opp_list, scores_list, game_result
    
    def _select_move(self, board: Board, moves: list) -> 'Move':
        best_move = None
        best_score = float('-inf') if board.side_to_move == Side.BLUE else float('inf')
        
        for move in moves:
            new_board = MoveGenerator.make_move(board, move)
            score = Evaluator.evaluate(new_board)
            
            if board.side_to_move == Side.BLUE:
                if score > best_score:
                    best_score = score
                    best_move = move
            else:
                if score < best_score:
                    best_score = score
                    best_move = move
        
        return best_move if best_move else random.choice(moves)
    
    def _add_game_result(self, scores: list, result: int) -> list:
        n = len(scores)
        adjusted_scores = []
        
        for i, score in enumerate(scores):
            weight = (i + 1) / n
            final_score = score * 0.7 + result * 1000 * 0.3 * weight
            adjusted_scores.append(int(final_score))
        
        return adjusted_scores
    
    def generate_batch(self, num_games: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        all_features_our = []
        all_features_opp = []
        all_scores = []
        all_results = []
        
        for i in range(num_games):
            features_our, features_opp, scores, result = self.generate_game()
            
            all_features_our.extend(features_our)
            all_features_opp.extend(features_opp)
            all_scores.extend(scores)
            all_results.extend([result] * len(scores))
            
            if (i + 1) % 10 == 0:
                print(f"  Generated {i + 1}/{num_games} games, total positions: {len(all_scores)}")
        
        return (
            np.array(all_features_our, dtype=np.float32),
            np.array(all_features_opp, dtype=np.float32),
            np.array(all_scores, dtype=np.float32),
            np.array(all_results, dtype=np.float32)
        )


def generate_training_data(output_path: str, num_games: int = 1000):
    print(f"Generating training data: {num_games} games")
    
    generator = SelfPlayGenerator(max_moves=150, exploration_rate=0.15)
    
    features_our, features_opp, scores, results = generator.generate_batch(num_games)
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    np.savez_compressed(
        output_path,
        features_our=features_our,
        features_opp=features_opp,
        scores=scores,
        game_result=results
    )
    
    print(f"Saved {len(scores)} positions to {output_path}")
    print(f"  Blue wins: {np.sum(results > 0):.0f}")
    print(f"  Red wins: {np.sum(results < 0):.0f}")
    print(f"  Draws: {np.sum(results == 0):.0f}")
    
    return output_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate training data for NNUE")
    parser.add_argument("--output", "-o", default="data/training_data.npz", help="Output file path")
    parser.add_argument("--games", "-n", type=int, default=100, help="Number of games to generate")
    
    args = parser.parse_args()
    
    start_time = time.time()
    generate_training_data(args.output, args.games)
    elapsed = time.time() - start_time
    print(f"Time elapsed: {elapsed:.2f} seconds")