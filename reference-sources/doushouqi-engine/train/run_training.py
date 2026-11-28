"""
Run the full NNUE training pipeline:
1. Generate self-play training data
2. Train the NNUE model
3. Export the model for use in the engine
"""

import sys
import os
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description="Full NNUE training pipeline for Dou Shou Qi")
    parser.add_argument("--games", "-g", type=int, default=500, help="Number of self-play games")
    parser.add_argument("--epochs", "-e", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch-size", "-b", type=int, default=256, help="Batch size")
    parser.add_argument("--output-dir", "-o", default="models", help="Output directory")
    parser.add_argument("--skip-data", action="store_true", help="Skip data generation if data exists")
    parser.add_argument("--data-file", default="data/training_data.npz", help="Path to training data")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.data_file) if os.path.dirname(args.data_file) else '.', exist_ok=True)
    
    print("=" * 60)
    print("Dou Shou Qi NNUE Training Pipeline")
    print("=" * 60)
    
    if not args.skip_data or not os.path.exists(args.data_file):
        print(f"\n[Step 1] Generating training data ({args.games} games)...")
        from train.generate_data import generate_training_data
        
        start_time = time.time()
        generate_training_data(args.data_file, args.games)
        elapsed = time.time() - start_time
        print(f"Data generation completed in {elapsed:.2f} seconds")
    else:
        print(f"\n[Step 1] Skipping data generation (using existing data: {args.data_file})")
    
    print(f"\n[Step 2] Training NNUE model...")
    from train.train_nnue import train_model
    
    start_time = time.time()
    train_model(
        data_path=args.data_file,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
    elapsed = time.time() - start_time
    print(f"Training completed in {elapsed:.2f} seconds")
    
    print(f"\n[Step 3] Testing trained model...")
    from src.board import Board
    from src.nnue import NNUE
    
    nnue = NNUE()
    nnue_path = os.path.join(args.output_dir, "nnue_quantized.bin")
    
    if os.path.exists(nnue_path):
        nnue.load(nnue_path)
        
        board = Board.from_initial()
        
        print("\nTest evaluation:")
        print(board.display())
        
        score = nnue.evaluate_fast(board)
        print(f"NNUE evaluation: {score}")
        
        from src.evaluate import Evaluator
        hand_score = Evaluator.evaluate(board)
        print(f"Hand-crafted evaluation: {hand_score}")
    
    print("\n" + "=" * 60)
    print("Training pipeline completed!")
    print(f"Model saved to: {args.output_dir}/")
    print("Files:")
    print(f"  - model_final.pt      (PyTorch checkpoint)")
    print(f"  - nnue_weights.npz    (Numpy weights)")
    print(f"  - nnue_quantized.bin  (Quantized weights for engine)")
    print("=" * 60)


if __name__ == "__main__":
    main()