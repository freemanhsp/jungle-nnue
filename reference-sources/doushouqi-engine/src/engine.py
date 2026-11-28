"""
UCI protocol interface for Dou Shou Qi engine
"""

import sys
import time
from typing import Optional
from .board import Board
from .move import Move, MoveGenerator
from .search import Engine
from .constants import INITIAL_FEN


class UCIEngine:
    def __init__(self):
        self.engine = Engine()
        self.running = True
        self.debug = False
    
    def send(self, message: str):
        print(message, flush=True)
    
    def receive(self) -> Optional[str]:
        try:
            return input().strip()
        except EOFError:
            return None
    
    def run(self):
        while self.running:
            command = self.receive()
            if command is None:
                break
            
            if self.debug:
                self.send(f"info string received: {command}")
            
            self.process_command(command)
    
    def process_command(self, command: str):
        parts = command.split()
        if not parts:
            return
        
        cmd = parts[0].lower()
        args = parts[1:]
        
        if cmd == "uci":
            self.handle_uci()
        elif cmd == "isready":
            self.handle_isready()
        elif cmd == "ucinewgame":
            self.handle_ucinewgame()
        elif cmd == "position":
            self.handle_position(args)
        elif cmd == "go":
            self.handle_go(args)
        elif cmd == "stop":
            self.handle_stop()
        elif cmd == "quit":
            self.handle_quit()
        elif cmd == "d" or cmd == "display":
            self.handle_display()
        elif cmd == "eval":
            self.handle_eval()
        elif cmd == "perft":
            self.handle_perft(args)
        elif cmd == "move":
            self.handle_move(args)
        elif cmd == "help":
            self.handle_help()
        else:
            if self.debug:
                self.send(f"info string unknown command: {cmd}")
    
    def handle_uci(self):
        self.send("id name DouShouQi Engine 0.1.0")
        self.send("id author DouShouQi Team")
        self.send("uciok")
    
    def handle_isready(self):
        self.send("readyok")
    
    def handle_ucinewgame(self):
        self.engine = Engine()
    
    def handle_position(self, args: list):
        if not args:
            return
        
        idx = 0
        
        if args[0] == "startpos":
            self.engine.set_position(None)
            idx = 1
        elif args[0] == "fen":
            fen_parts = []
            idx = 1
            while idx < len(args) and args[idx] != "moves":
                fen_parts.append(args[idx])
                idx += 1
            fen = " ".join(fen_parts)
            self.engine.set_position(fen)
        
        if idx < len(args) and args[idx] == "moves":
            idx += 1
            while idx < len(args):
                move_str = args[idx]
                self.engine.make_move(move_str)
                idx += 1
    
    def handle_go(self, args: list):
        depth = None
        time_limit = 0.0
        
        i = 0
        while i < len(args):
            if args[i] == "depth" and i + 1 < len(args):
                depth = int(args[i + 1])
                i += 2
            elif args[i] == "movetime" and i + 1 < len(args):
                time_limit = float(args[i + 1]) / 1000.0
                i += 2
            elif args[i] == "infinite":
                depth = 20
                i += 1
            else:
                i += 1
        
        if depth is None and time_limit == 0:
            depth = 6
        
        start_time = time.time()
        move, score = self.engine.go(depth, time_limit)
        elapsed = time.time() - start_time
        
        nodes = self.engine.searcher.nodes_searched
        nps = int(nodes / elapsed) if elapsed > 0 else 0
        
        depth_str = depth if depth else 0
        self.send(f"info depth {depth_str} score cp {score} nodes {nodes} nps {nps} time {int(elapsed * 1000)}")
        
        if move:
            self.send(f"bestmove {move}")
        else:
            self.send("bestmove 0000")
    
    def handle_stop(self):
        self.engine.searcher.stop_search = True
    
    def handle_quit(self):
        self.running = False
    
    def handle_display(self):
        board_str = self.engine.display()
        for line in board_str.strip().split('\n'):
            self.send(f"info string {line}")
    
    def handle_eval(self):
        score = self.engine.evaluate_position()
        self.send(f"info string evaluation: {score}")
    
    def handle_perft(self, args: list):
        if not args:
            depth = 1
        else:
            depth = int(args[0])
        
        nodes = self.perft(self.engine.board, depth)
        self.send(f"info string perft {depth}: {nodes}")
    
    def perft(self, board: Board, depth: int) -> int:
        if depth == 0:
            return 1
        
        moves = MoveGenerator.generate_moves(board)
        
        if depth == 1:
            return len(moves)
        
        nodes = 0
        for move in moves:
            new_board = MoveGenerator.make_move(board, move)
            nodes += self.perft(new_board, depth - 1)
        
        return nodes
    
    def handle_move(self, args: list):
        if not args:
            return
        
        move_str = args[0]
        self.engine.make_move(move_str)
        self.handle_display()
    
    def handle_help(self):
        help_text = """
Available commands:
  uci                     - Show engine info
  isready                 - Check if engine is ready
  ucinewgame              - Start new game
  position startpos       - Set initial position
  position fen <fen>      - Set position from FEN
  position ... moves ...  - Apply moves to position
  go depth <n>            - Search to depth n
  go movetime <ms>        - Search for n milliseconds
  go infinite             - Search indefinitely (stop with 'stop')
  stop                    - Stop searching
  d / display             - Show current board
  eval                    - Show position evaluation
  perft <depth>           - Count nodes at depth
  move <move>             - Make a move (e.g., A7A6)
  help                    - Show this help
  quit                    - Exit engine
"""
        for line in help_text.strip().split('\n'):
            self.send(f"info string {line}")