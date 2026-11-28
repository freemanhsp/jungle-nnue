from dataclasses import dataclass


@dataclass
class Config:
    # Board geometry
    board_rows: int = 9
    board_cols: int = 7
    num_squares: int = 63
    num_pieces: int = 16
    num_actions: int = 1008  # 16 * 63

    # State encoding
    num_input_planes: int = 23  # 16 piece + 1 turn + 6 terrain

    # Network
    num_res_blocks: int = 5
    num_filters: int = 128

    # MCTS
    num_simulations: int = 800
    c_puct: float = 1.5
    temperature_threshold: int = 30
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25

    # Training
    learning_rate: float = 0.01
    weight_decay: float = 1e-4
    batch_size: int = 256
    num_epochs: int = 10
    replay_buffer_size: int = 100_000

    # Self-play
    num_self_play_games: int = 100
    max_game_length: int = 300

    # Evaluation
    eval_games: int = 40
    eval_threshold: float = 0.55
