"""
Training script for Dou Shou Qi NNUE model
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
import time
import argparse
from pathlib import Path

from train.model import DouShouQiNNUE, DouShouQiDataset


def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    num_batches = 0
    
    for features_our, features_opp, scores, results in dataloader:
        features_our = features_our.to(device)
        features_opp = features_opp.to(device)
        scores = scores.to(device)
        
        optimizer.zero_grad()
        
        predictions = model(features_our, features_opp)
        
        loss = criterion(predictions, scores)
        
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


def evaluate_model(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    total_mae = 0
    num_samples = 0
    
    with torch.no_grad():
        for features_our, features_opp, scores, results in dataloader:
            features_our = features_our.to(device)
            features_opp = features_opp.to(device)
            scores = scores.to(device)
            
            predictions = model(features_our, features_opp)
            
            loss = criterion(predictions, scores)
            total_loss += loss.item() * len(scores)
            
            mae = torch.abs(predictions - scores).sum().item()
            total_mae += mae
            num_samples += len(scores)
    
    return total_loss / num_samples, total_mae / num_samples


def train_model(
    data_path: str,
    output_dir: str,
    epochs: int = 20,
    batch_size: int = 512,
    learning_rate: float = 0.001,
    hidden1_dim: int = 256,
    hidden2_dim: int = 32,
    device_name: str = "auto"
):
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    
    print(f"Using device: {device}")
    
    print(f"Loading dataset from {data_path}")
    dataset = DouShouQiDataset(data_path)
    print(f"Total samples: {len(dataset)}")
    
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    
    model = DouShouQiNNUE()
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    best_model_state = None
    
    os.makedirs(output_dir, exist_ok=True)
    
    for epoch in range(epochs):
        start_time = time.time()
        
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_mae = evaluate_model(model, val_loader, criterion, device)
        
        scheduler.step(val_loss)
        
        elapsed = time.time() - start_time
        
        print(f"Epoch {epoch + 1}/{epochs} - "
              f"Train Loss: {train_loss:.4f}, "
              f"Val Loss: {val_loss:.4f}, "
              f"Val MAE: {val_mae:.2f}, "
              f"Time: {elapsed:.2f}s")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            
            checkpoint_path = os.path.join(output_dir, f"model_epoch_{epoch + 1}.pt")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_mae': val_mae,
            }, checkpoint_path)
            print(f"  Saved checkpoint: {checkpoint_path}")
    
    if best_model_state:
        model.load_state_dict(best_model_state)
    
    final_path = os.path.join(output_dir, "model_final.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'hidden1_dim': hidden1_dim,
        'hidden2_dim': hidden2_dim,
    }, final_path)
    print(f"Saved final model: {final_path}")
    
    export_path = os.path.join(output_dir, "nnue_weights.npz")
    state_dict = model.export_to_numpy()
    np.savez_compressed(export_path, **state_dict)
    print(f"Exported weights to numpy: {export_path}")
    
    quantized_path = os.path.join(output_dir, "nnue_quantized.bin")
    quantized = model.quantize_export()
    
    from src.nnue import NNUE
    nnue = NNUE()
    nnue.load_from_dict(quantized)
    nnue.save(quantized_path)
    print(f"Exported quantized weights: {quantized_path}")
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Train NNUE model for Dou Shou Qi")
    parser.add_argument("--data", "-d", required=True, help="Path to training data (.npz)")
    parser.add_argument("--output", "-o", default="models", help="Output directory for models")
    parser.add_argument("--epochs", "-e", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch-size", "-b", type=int, default=512, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--device", default="auto", help="Device to use (auto/cpu/cuda)")
    
    args = parser.parse_args()
    
    train_model(
        data_path=args.data,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device_name=args.device
    )


if __name__ == "__main__":
    main()