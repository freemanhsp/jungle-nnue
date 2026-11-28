"""
PyTorch NNUE Model for Dou Shou Qi

Used for training only. The trained weights will be exported to numpy format.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DouShouQiNNUE(nn.Module):
    INPUT_DIM = 8 * 63 * 2 + 63 * 4
    HIDDEN1_DIM = 256
    HIDDEN2_DIM = 32
    
    def __init__(self):
        super().__init__()
        
        self.fc1_our = nn.Linear(self.INPUT_DIM, self.HIDDEN1_DIM, bias=True)
        self.fc1_opp = nn.Linear(self.INPUT_DIM, self.HIDDEN1_DIM, bias=True)
        
        self.fc2 = nn.Linear(self.HIDDEN1_DIM * 2, self.HIDDEN2_DIM, bias=True)
        
        self.fc3 = nn.Linear(self.HIDDEN2_DIM, 1, bias=True)
        
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.kaiming_normal_(param, mode='fan_in', nonlinearity='relu')
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def forward(self, features_our, features_opp):
        hidden_our = F.relu(self.fc1_our(features_our))
        hidden_opp = F.relu(self.fc1_opp(features_opp))
        
        hidden_concat = torch.cat([hidden_our, hidden_opp], dim=-1)
        
        hidden2 = F.relu(self.fc2(hidden_concat))
        
        output = self.fc3(hidden2)
        
        return output.squeeze(-1)
    
    def forward_with_clipping(self, features_our, features_opp, clip_value=127):
        hidden_our = torch.clamp(self.fc1_our(features_our), 0, clip_value)
        hidden_opp = torch.clamp(self.fc1_opp(features_opp), 0, clip_value)
        
        hidden_concat = torch.cat([hidden_our, hidden_opp], dim=-1)
        
        hidden2 = torch.clamp(self.fc2(hidden_concat) ** 2 / 64, 0, clip_value)
        
        output = self.fc3(hidden2)
        
        return output.squeeze(-1)
    
    def export_to_numpy(self) -> dict:
        state_dict = {}
        
        with torch.no_grad():
            state_dict['w1_our'] = self.fc1_our.weight.detach().cpu().numpy()
            state_dict['b1_our'] = self.fc1_our.bias.detach().cpu().numpy()
            state_dict['w1_opp'] = self.fc1_opp.weight.detach().cpu().numpy()
            state_dict['b1_opp'] = self.fc1_opp.bias.detach().cpu().numpy()
            
            state_dict['b1'] = np.concatenate([state_dict['b1_our'], state_dict['b1_opp']])
            
            state_dict['w2'] = self.fc2.weight.detach().cpu().numpy().T
            state_dict['b2'] = self.fc2.bias.detach().cpu().numpy()
            
            state_dict['w3'] = self.fc3.weight.detach().cpu().numpy().T
            state_dict['b3'] = self.fc3.bias.detach().cpu().numpy()
            
            state_dict['w1_our'] = state_dict['w1_our'].T
            state_dict['w1_opp'] = state_dict['w1_opp'].T
        
        return state_dict
    
    def quantize_export(self, scale=64) -> dict:
        state_dict = self.export_to_numpy()
        
        quantized = {}
        for key, value in state_dict.items():
            if 'w' in key:
                quantized[key] = (value * scale).astype(np.int16)
            elif 'b' in key:
                if key == 'b1':
                    quantized[key] = (value * scale).astype(np.int32)
                elif key == 'b2':
                    quantized[key] = (value * scale).astype(np.int32)
                elif key == 'b3':
                    quantized[key] = (value * 400).astype(np.int32)
        
        quantized['scale'] = scale
        return quantized


class DouShouQiDataset(torch.utils.data.Dataset):
    def __init__(self, data_path: str):
        self.data = np.load(data_path, allow_pickle=True)
        
        self.features_our = self.data['features_our']
        self.features_opp = self.data['features_opp']
        self.scores = self.data['scores']
        
        if 'game_result' in self.data:
            self.game_results = self.data['game_result']
        else:
            self.game_results = np.zeros(len(self.scores))
    
    def __len__(self):
        return len(self.scores)
    
    def __getitem__(self, idx):
        return (
            torch.tensor(self.features_our[idx], dtype=torch.float32),
            torch.tensor(self.features_opp[idx], dtype=torch.float32),
            torch.tensor(self.scores[idx], dtype=torch.float32),
            torch.tensor(self.game_results[idx], dtype=torch.float32)
        )


if __name__ == "__main__":
    model = DouShouQiNNUE()
    
    features_our = torch.randn(10, DouShouQiNNUE.INPUT_DIM)
    features_opp = torch.randn(10, DouShouQiNNUE.INPUT_DIM)
    
    output = model(features_our, features_opp)
    print(f"Model output shape: {output.shape}")
    print(f"Sample outputs: {output[:5]}")
    
    state_dict = model.export_to_numpy()
    for key, value in state_dict.items():
        print(f"{key}: shape={value.shape}, dtype={value.dtype}")