"""Frozen 0014 CNN value adapter; original 22 planes, WLD, and float64 inference."""
import json
from pathlib import Path
import numpy as np
import torch
from ..data.development import sha256_file
from ..paired_training import CHECKPOINT_SCHEMA, CNN_SCHEMA, ValueCNN
from .context import observation


class FrozenCNN:
    def __init__(self, model):
        self.model=model.double().eval()
        self.model.requires_grad_(False)
        self.template=np.zeros((22,9,7),dtype=np.float64)
        self.template[16]=1
        self.template[17,8,3]=1;self.template[18,0,3]=1
        for x,y in ((3,7),(2,8),(4,8)):self.template[19,y,x]=1
        for x,y in ((3,1),(2,0),(4,0)):self.template[20,y,x]=1
        for y in (3,4,5):
            for x in (1,2,4,5):self.template[21,y,x]=1

    @classmethod
    def load(cls, root: Path, freeze_item: dict):
        if (freeze_item['condition']!='cnn-h64-soft' or freeze_item['seed']!=1729 or
                freeze_item['selected_step']!=1024 or freeze_item['spec']!=
                {'input':'cnn','hidden':64,'schema':CNN_SCHEMA}):
            raise ValueError('only the original frozen CNN seed1729 step1024 is supported')
        path=root/freeze_item['checkpoint']
        if sha256_file(path)!=freeze_item['sha256']:raise ValueError('frozen CNN weight changed')
        data=torch.load(path,map_location='cpu',weights_only=True)
        if data['schema']!=CHECKPOINT_SCHEMA or data['spec']!=freeze_item['spec'] or data['selected_step']!=1024:
            raise ValueError('frozen CNN semantics differ')
        model=ValueCNN(data['spec']);model.load_state_dict(data['state'],strict=True)
        return cls(model)

    def encode(self, position):
        obs=observation(position,check_terminal=False)
        pieces=np.asarray(obs['board']);squares=np.flatnonzero(pieces);active=pieces[squares]
        board=self.template.copy()
        board[np.abs(active)-1+8*(active<0),squares//7,squares%7]=1
        return torch.from_numpy(board[None]),torch.tensor([obs['common_globals']],dtype=torch.float64)

    def probabilities(self, position):
        with torch.inference_mode():
            p=self.model(*self.encode(position)).softmax(1)[0].tolist()
        return tuple(p)

    def __call__(self, position):
        win,loss,_=self.probabilities(position)
        return win-loss
