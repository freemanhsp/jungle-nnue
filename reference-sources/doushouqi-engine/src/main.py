"""
Main entry point for Dou Shou Qi engine
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.engine import UCIEngine


def main():
    engine = UCIEngine()
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "--help" or sys.argv[1] == "-h":
            print("Dou Shou Qi Engine v0.1.0")
            print("Usage: uv run src/main.py")
            print("       Run the engine in UCI mode")
            print("")
            print("Commands:")
            print("  uci          - Show engine info")
            print("  isready      - Check if ready")
            print("  position ... - Set position")
            print("  go ...       - Start search")
            print("  quit         - Exit")
            return
    
    engine.run()


if __name__ == "__main__":
    main()