"""
NNUE Network for Dou Shou Qi

Architecture (similar to Stockfish NNUE):
- Input: HalfKP-style features (~800 dimensions)
- Hidden Layer 1: 256 neurons (per side, combined)
- Hidden Layer 2: 32 neurons
- Output: 1 neuron (position evaluation)

All weights use quantized integers for fast inference.
"""

import numpy as np
from typing import Tuple, Optional
import struct


class NNUE:
    INPUT_DIM = 8 * 63 * 2 + 63 * 4
    HIDDEN1_DIM = 256
    HIDDEN2_DIM = 32
    OUTPUT_DIM = 1
    
    SCALE = 400
    
    def __init__(self):
        self.w1_our = np.zeros((self.INPUT_DIM, self.HIDDEN1_DIM), dtype=np.int16)
        self.w1_opp = np.zeros((self.INPUT_DIM, self.HIDDEN1_DIM), dtype=np.int16)
        self.b1 = np.zeros(self.HIDDEN1_DIM * 2, dtype=np.int32)
        
        self.w2 = np.zeros((self.HIDDEN1_DIM * 2, self.HIDDEN2_DIM), dtype=np.int16)
        self.b2 = np.zeros(self.HIDDEN2_DIM, dtype=np.int32)
        
        self.w3 = np.zeros((self.HIDDEN2_DIM, self.OUTPUT_DIM), dtype=np.int16)
        self.b3 = np.zeros(self.OUTPUT_DIM, dtype=np.int32)
        
        self._initialized = False
    
    def initialize_random(self, seed: int = 42):
        rng = np.random.default_rng(seed)
        
        self.w1_our = (rng.standard_normal(self.w1_our.shape) * 10).astype(np.int16)
        self.w1_opp = (rng.standard_normal(self.w1_opp.shape) * 10).astype(np.int16)
        self.b1 = (rng.standard_normal(self.b1.shape)).astype(np.int32)
        
        self.w2 = (rng.standard_normal(self.w2.shape) * 10).astype(np.int16)
        self.b2 = (rng.standard_normal(self.b2.shape)).astype(np.int32)
        
        self.w3 = (rng.standard_normal(self.w3.shape) * 10).astype(np.int16)
        self.b3 = (rng.standard_normal(self.b3.shape)).astype(np.int32)
        
        self._initialized = True
    
    def crelu(self, x: np.ndarray) -> np.ndarray:
        return np.clip(x, 0, 127)
    
    def screlu(self, x: np.ndarray) -> np.ndarray:
        return np.clip(x * x // 64, 0, 127)
    
    def forward(self, features_our: np.ndarray, features_opp: np.ndarray) -> int:
        if not self._initialized:
            self.initialize_random()
        
        accum_our = self.b1[:self.HIDDEN1_DIM].copy()
        accum_opp = self.b1[self.HIDDEN1_DIM:].copy()
        
        active_our = features_our.nonzero()[0]
        active_opp = features_opp.nonzero()[0]
        
        for idx in active_our:
            accum_our += self.w1_our[idx]
        for idx in active_opp:
            accum_opp += self.w1_opp[idx]
        
        hidden1 = np.concatenate([accum_our, accum_opp])
        hidden1_relu = self.crelu(hidden1)
        
        hidden2 = np.dot(hidden1_relu.astype(np.int32), self.w2) + self.b2
        hidden2_relu = self.screlu(hidden2)
        
        output = np.dot(hidden2_relu.astype(np.int32), self.w3) + self.b3
        
        return int(output[0] / self.SCALE)
    
    def forward_fast(self, active_our: list, active_opp: list) -> int:
        if not self._initialized:
            self.initialize_random()
        
        accum_our = self.b1[:self.HIDDEN1_DIM].copy().astype(np.int32)
        accum_opp = self.b1[self.HIDDEN1_DIM:].copy().astype(np.int32)
        
        for idx in active_our:
            accum_our += self.w1_our[idx].astype(np.int32)
        for idx in active_opp:
            accum_opp += self.w1_opp[idx].astype(np.int32)
        
        hidden1 = np.concatenate([accum_our, accum_opp])
        hidden1_relu = np.clip(hidden1, 0, 127)
        
        hidden2 = np.dot(hidden1_relu.astype(np.int32), self.w2.astype(np.int32)) + self.b2
        hidden2_relu = np.clip(hidden2 * hidden2 // 64, 0, 127)
        
        output = np.dot(hidden2_relu.astype(np.int32), self.w3.astype(np.int32).flatten()) + self.b3[0]
        
        return int(output / self.SCALE)
    
    def evaluate(self, board) -> int:
        from .nnue_features import NNUEHalfKP
        features_our, features_opp = NNUEHalfKP.get_features(board)
        return self.forward(features_our, features_opp)
    
    def evaluate_fast(self, board) -> int:
        from .nnue_features import NNUEHalfKP
        active_our, active_opp = NNUEHalfKP.get_active_features(board)
        return self.forward_fast(active_our, active_opp)
    
    def save(self, filepath: str):
        with open(filepath, 'wb') as f:
            f.write(b'DSQN')
            f.write(struct.pack('<I', 1))
            
            f.write(self.w1_our.tobytes())
            f.write(self.w1_opp.tobytes())
            f.write(self.b1.tobytes())
            f.write(self.w2.tobytes())
            f.write(self.b2.tobytes())
            f.write(self.w3.tobytes())
            f.write(self.b3.tobytes())
    
    def load(self, filepath: str):
        with open(filepath, 'rb') as f:
            magic = f.read(4)
            if magic != b'DSQN':
                raise ValueError("Invalid file format")
            
            version = struct.unpack('<I', f.read(4))[0]
            if version != 1:
                raise ValueError(f"Unsupported version: {version}")
            
            w1_our_size = self.INPUT_DIM * self.HIDDEN1_DIM * 2
            w1_opp_size = self.INPUT_DIM * self.HIDDEN1_DIM * 2
            b1_size = self.HIDDEN1_DIM * 2 * 4
            w2_size = self.HIDDEN1_DIM * 2 * self.HIDDEN2_DIM * 2
            b2_size = self.HIDDEN2_DIM * 4
            w3_size = self.HIDDEN2_DIM * 2
            b3_size = 4
            
            self.w1_our = np.frombuffer(f.read(w1_our_size), dtype=np.int16).reshape(self.w1_our.shape).copy()
            self.w1_opp = np.frombuffer(f.read(w1_opp_size), dtype=np.int16).reshape(self.w1_opp.shape).copy()
            self.b1 = np.frombuffer(f.read(b1_size), dtype=np.int32).copy()
            self.w2 = np.frombuffer(f.read(w2_size), dtype=np.int16).reshape(self.w2.shape).copy()
            self.b2 = np.frombuffer(f.read(b2_size), dtype=np.int32).copy()
            self.w3 = np.frombuffer(f.read(w3_size), dtype=np.int16).reshape(self.w3.shape).copy()
            self.b3 = np.frombuffer(f.read(b3_size), dtype=np.int32).copy()
            
            self._initialized = True
    
    def load_from_dict(self, state_dict: dict):
        self.w1_our = state_dict['w1_our'].astype(np.int16)
        self.w1_opp = state_dict['w1_opp'].astype(np.int16)
        self.b1 = state_dict['b1'].astype(np.int32)
        self.w2 = state_dict['w2'].astype(np.int16)
        self.b2 = state_dict['b2'].astype(np.int32)
        self.w3 = state_dict['w3'].astype(np.int16)
        self.b3 = state_dict['b3'].astype(np.int32)
        self._initialized = True
