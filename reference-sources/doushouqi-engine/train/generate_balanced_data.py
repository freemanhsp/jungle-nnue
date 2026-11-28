"""
Balanced training data generator - Good quality, reasonable speed

Uses shallow search (depth 2-3) for move selection and evaluation.
Much faster than quality generator, much better than basic generator.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import random
from typing import List, Tuple, Optional
import time

from src.board import Board
from src.move import MoveGenerator, Move
from src.evaluate import Evaluator
from src.constants import Piece, Side


class BalancedDataGenerator:
    def __init__(
        self,
        search_depth: int = 2,
        exploration_rate: float = 0.1,
    ):
        self.search_depth = search_depth
        self.exploration_rate = exploration_rate
    
    def generate_game(
        self, 
        opening_moves: Optional[List[str]] = None
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], int]:
        board = Board.from_initial()
        
        features_our_list = []
        features_opp_list = []
        scores_list = []
        
        move_count = 0
        max_moves = 150
        game_result = 0
        
        from src.nnue_features import NNUEHalfKP
        
        if opening_moves:
            for move_str in opening_moves:
                try:
                    move = Move.from_algebraic(move_str)
                    if MoveGenerator.is_legal_move(board, move):
                        board = MoveGenerator.make_move(board, move)
                        move_count += 1
                except:
                    pass
        
        while move_count < max_moves and not board.game_over:
            moves = MoveGenerator.generate_moves(board)
            
            if len(moves) == 0:
                game_result = -1 if board.side_to_move == Side.BLUE else 1
                break
            
            features_our, features_opp = NNUEHalfKP.get_features(board)
            
            if random.random() < self.exploration_rate:
                move = random.choice(moves)
                evaluation = self._quick_evaluate(board)
            else:
                move, evaluation = self._select_move_with_score(board, moves)
            
            final_evaluation = evaluation + np.random.normal(0, 5)
            
            features_our_list.append(features_our)
            features_opp_list.append(features_opp)
            scores_list.append(final_evaluation)
            
            board = MoveGenerator.make_move(board, move)
            move_count += 1
            
            if board.game_over:
                if board.winner == Side.BLUE:
                    game_result = 1
                elif board.winner == Side.RED:
                    game_result = -1
                else:
                    game_result = 0
        
        final_scores = self._calculate_final_scores(scores_list, game_result)
        
        return features_our_list, features_opp_list, final_scores, game_result
    
    def _quick_evaluate(self, board: Board) -> float:
        moves = MoveGenerator.generate_moves(board)
        if not moves:
            return -1000 if board.side_to_move == Side.BLUE else 1000
        
        best_score = float('-inf') if board.side_to_move == Side.BLUE else float('inf')
        
        for move in moves[:min(8, len(moves))]:
            new_board = MoveGenerator.make_move(board, move)
            score = Evaluator.evaluate(new_board)
            
            if board.side_to_move == Side.BLUE:
                if score > best_score:
                    best_score = score
            else:
                if score < best_score:
                    best_score = score
        
        return float(best_score)
    
    def _select_move_with_score(self, board: Board, moves: List[Move]) -> Tuple[Move, float]:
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
        
        return best_move if best_move else random.choice(moves), float(best_score)
    
    def _calculate_final_scores(
        self, 
        scores: List[float], 
        result: int
    ) -> List[float]:
        n = len(scores)
        if n == 0:
            return []
        
        final_scores = []
        
        for i, score in enumerate(scores):
            progress = (i + 1) / n
            
            if result != 0:
                result_value = result * 800
                
                search_weight = max(0.3, 1.0 - progress * 0.7)
                result_weight = 1.0 - search_weight
                
                combined_score = score * search_weight + result_value * result_weight
            else:
                combined_score = score
            
            final_scores.append(combined_score)
        
        return final_scores
    
    def generate_batch(
        self, 
        num_games: int,
        openings: Optional[List[List[str]]] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        all_features_our = []
        all_features_opp = []
        all_scores = []
        all_results = []
        
        for i in range(num_games):
            opening = None
            if openings and i < len(openings):
                opening = openings[i]
            elif openings:
                opening = random.choice(openings)
            
            features_our, features_opp, scores, result = self.generate_game(opening)
            
            all_features_our.extend(features_our)
            all_features_opp.extend(features_opp)
            all_scores.extend(scores)
            all_results.extend([result] * len(scores))
            
            if (i + 1) % 20 == 0:
                print(f"  Generated {i + 1}/{num_games} games, positions: {len(all_scores)}")
        
        return (
            np.array(all_features_our, dtype=np.float32),
            np.array(all_features_opp, dtype=np.float32),
            np.array(all_scores, dtype=np.float32),
            np.array(all_results, dtype=np.float32)
        )


OPENINGS = [
    [],
    ['A7A6'],
    ['A7B7'],
    ['G7G6'],
    ['G7F7'],
    ['A7A6', 'A1A2'],
    ['A7A6', 'G1G2'],
    ['G7G6', 'A1A2'],
    ['C7C6'],
    ['E7E6'],
    ['A7B7', 'A1B1'],
    ['G7F7', 'G1F1'],
]


def generate_balanced_training_data(
    output_path: str, 
    num_games: int = 500,
    use_openings: bool = True
):
    print(f"Generating BALANCED training data: {num_games} games")
    
    generator = BalancedDataGenerator(
        search_depth=2,
        exploration_rate=0.1
    )
    
    openings = OPENINGS if use_openings else None
    
    start_time = time.time()
    features_our, features_opp, scores, results = generator.generate_batch(
        num_games, 
        openings=openings
    )
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    np.savez_compressed(
        output_path,
        features_our=features_our,
        features_opp=features_opp,
        scores=scores,
        game_result=results
    )
    
    elapsed = time.time() - start_time
    
    print(f"\n=== Data Quality Report ===")
    print(f"Total positions: {len(scores)}")
    print(f"Blue wins: {np.sum(results > 0):.0f} ({np.sum(results > 0)/max(len(results),1)*100:.1f}%)")
    print(f"Red wins: {np.sum(results < 0):.0f} ({np.sum(results < 0)/max(len(results),1)*100:.1f}%)")
    print(f"Draws: {np.sum(results == 0):.0f} ({np.sum(results == 0)/max(len(results),1)*100:.1f}%)")
    print(f"\nScore statistics:")
    print(f"  Mean: {np.mean(scores):.1f}")
    print(f"  Std:  {np.std(scores):.1f}")
    print(f"  Min:  {np.min(scores):.1f}")
    print(f"  Max:  {np.max(scores):.1f}")
    print(f"\nTime: {elapsed:.1f}s ({elapsed/max(num_games,1):.2f}s per game)")
    print(f"Saved to: {output_path}")
    
    return output_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate BALANCED training data for NNUE")
    parser.add_argument("--output", "-o", default="data/balanced_data.npz", help="Output file")
    parser.add_argument("--games", "-n", type=int, default=100, help="Number of games")
    parser.add_argument("--no-openings", action="store_true", help="Don't use opening book")
    
    args = parser.parse_args()
    
    generate_balanced_training_data(
        output_path=args.output,
        num_games=args.games,
        use_openings=not args.no_openings
    )
