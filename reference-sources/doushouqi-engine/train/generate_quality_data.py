"""
High-quality training data generator for NNUE

Improvements over basic self-play:
1. Use deep search to get accurate position evaluations
2. Use multiple search depths and combine evaluations
3. Better exploration strategy (not just random)
4. Use game result with proper weighting
5. Generate diverse positions from openings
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
from src.search import Searcher
from src.evaluate import Evaluator
from src.constants import Piece, Side


class QualityDataGenerator:
    def __init__(
        self,
        search_depth: int = 4,
        exploration_rate: float = 0.05,
        temperature: float = 0.5,
        add_noise: bool = True
    ):
        self.search_depth = search_depth
        self.exploration_rate = exploration_rate
        self.temperature = temperature
        self.add_noise = add_noise
        self.searcher = Searcher()
    
    def generate_game(
        self, 
        opening_moves: Optional[List[str]] = None
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], int, List[str]]:
        board = Board.from_initial()
        
        features_our_list = []
        features_opp_list = []
        scores_list = []
        moves_list = []
        
        move_count = 0
        max_moves = 200
        game_result = 0
        
        from src.nnue_features import NNUEHalfKP
        
        if opening_moves:
            for move_str in opening_moves:
                move = Move.from_algebraic(move_str)
                if MoveGenerator.is_legal_move(board, move):
                    board = MoveGenerator.make_move(board, move)
                    move_count += 1
        
        while move_count < max_moves and not board.game_over:
            moves = MoveGenerator.generate_moves(board)
            
            if len(moves) == 0:
                game_result = -1 if board.side_to_move == Side.BLUE else 1
                break
            
            move, move_score = self._select_move_with_score(board, moves)
            
            features_our, features_opp = NNUEHalfKP.get_features(board)
            
            evaluation = self._evaluate_position_deep(board)
            
            features_our_list.append(features_our)
            features_opp_list.append(features_opp)
            scores_list.append(evaluation)
            moves_list.append(move.to_algebraic())
            
            board = MoveGenerator.make_move(board, move)
            move_count += 1
            
            if board.game_over:
                if board.winner == Side.BLUE:
                    game_result = 1
                elif board.winner == Side.RED:
                    game_result = -1
                else:
                    game_result = 0
        
        final_scores = self._calculate_final_scores(scores_list, game_result, move_count)
        
        return features_our_list, features_opp_list, final_scores, game_result, moves_list
    
    def _select_move_with_score(self, board: Board, moves: List[Move]) -> Tuple[Move, int]:
        if random.random() < self.exploration_rate:
            return random.choice(moves), 0
        
        best_move = None
        best_score = float('-inf') if board.side_to_move == Side.BLUE else float('inf')
        
        for move in moves:
            new_board = MoveGenerator.make_move(board, move)
            
            self.searcher.nodes_searched = 0
            self.searcher.stop_search = False
            score, _ = self.searcher.alpha_beta(
                new_board, 
                2,
                -Searcher.INFINITY, 
                Searcher.INFINITY,
                board.side_to_move != Side.BLUE
            )
            
            if board.side_to_move == Side.BLUE:
                if score > best_score:
                    best_score = score
                    best_move = move
            else:
                if score < best_score:
                    best_score = score
                    best_move = move
        
        return best_move if best_move else random.choice(moves), best_score
    
    def _evaluate_position_deep(self, board: Board) -> float:
        self.searcher.nodes_searched = 0
        self.searcher.stop_search = False
        
        score, _ = self.searcher.alpha_beta(
            board, 
            self.search_depth, 
            -Searcher.INFINITY, 
            Searcher.INFINITY,
            board.side_to_move == Side.BLUE
        )
        
        if board.side_to_move == Side.RED:
            score = -score
        
        if self.add_noise:
            noise = np.random.normal(0, 10)
            score += noise
        
        return float(score)
    
    def _calculate_final_scores(
        self, 
        scores: List[float], 
        result: int, 
        total_moves: int
    ) -> List[float]:
        n = len(scores)
        if n == 0:
            return []
        
        final_scores = []
        
        for i, score in enumerate(scores):
            game_progress = (i + 1) / n
            
            if result != 0:
                result_value = result * 1000
                
                search_weight = 1.0 - game_progress * 0.6
                result_weight = game_progress * 0.6
                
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
        
        games_generated = 0
        
        for i in range(num_games):
            opening = None
            if openings and i < len(openings):
                opening = openings[i]
            elif openings:
                opening = random.choice(openings)
            
            features_our, features_opp, scores, result, moves = self.generate_game(opening)
            
            all_features_our.extend(features_our)
            all_features_opp.extend(features_opp)
            all_scores.extend(scores)
            all_results.extend([result] * len(scores))
            
            games_generated += 1
            
            if (i + 1) % 5 == 0:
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
]


def generate_quality_training_data(
    output_path: str, 
    num_games: int = 1000,
    search_depth: int = 4,
    use_openings: bool = True
):
    print(f"Generating HIGH-QUALITY training data: {num_games} games")
    print(f"  Search depth: {search_depth}")
    print(f"  Using openings: {use_openings}")
    
    generator = QualityDataGenerator(
        search_depth=search_depth,
        exploration_rate=0.05,
        temperature=0.3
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
    print(f"Blue wins: {np.sum(results > 0):.0f} ({np.sum(results > 0)/len(results)*100:.1f}%)")
    print(f"Red wins: {np.sum(results < 0):.0f} ({np.sum(results < 0)/len(results)*100:.1f}%)")
    print(f"Draws: {np.sum(results == 0):.0f} ({np.sum(results == 0)/len(results)*100:.1f}%)")
    print(f"\nScore statistics:")
    print(f"  Mean: {np.mean(scores):.1f}")
    print(f"  Std:  {np.std(scores):.1f}")
    print(f"  Min:  {np.min(scores):.1f}")
    print(f"  Max:  {np.max(scores):.1f}")
    print(f"\nTime: {elapsed:.1f}s ({elapsed/num_games:.2f}s per game)")
    print(f"Saved to: {output_path}")
    
    return output_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate HIGH-QUALITY training data for NNUE")
    parser.add_argument("--output", "-o", default="data/quality_training_data.npz", help="Output file")
    parser.add_argument("--games", "-n", type=int, default=100, help="Number of games")
    parser.add_argument("--depth", "-d", type=int, default=4, help="Search depth")
    parser.add_argument("--no-openings", action="store_true", help="Don't use opening book")
    
    args = parser.parse_args()
    
    generate_quality_training_data(
        output_path=args.output,
        num_games=args.games,
        search_depth=args.depth,
        use_openings=not args.no_openings
    )
