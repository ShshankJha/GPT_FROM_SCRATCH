import torch 
from torch.utils.data import dataset, DataLoader
from torch.nn.functional import softmax
from torch import nn

from pathlib import *
from tokenizers import Tokenizer

class GPT(nn.Module):
    def __init__(self, GPT_CONFIG):
        super().__init__()
        self.tokemb = nn.Embedding(GPT_CONFIG["vocab_size"], GPT_CONFIG["emd_dim"])
        self.posemb = nn.Embedding(GPT_CONFIG["context_size"], GPT_CONFIG['emd_dim'])
        self.drop_emb = nn.Dropout(GPT_CONFIG["drop_rate"])
        self.trf_blocks = nn.Sequential(
            *[DummyTransformerBlock(GPT_CONFIG) for _ in range(GPT_CONFIG["n_layers"])]
        )

        self.final_norm = DummyLayerNorm(GPT_CONFIG['emd_dim'])
        self.out_head = nn.Linear(GPT_CONFIG["emd_dim"], GPT_CONFIG["vocab_size"],bias=False)

    def forward(self, idx):
        Batches, Tokens = idx.shape
        tok = self.tokemb(idx)
        pos = torch.arange(Tokens, device= idx.device)

        positional = self.posemb(pos)

        x = tok + positional
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x) 

class DummyTransformerBlock(nn.Module):
    def __init__(self, cfg):
        super.__init__()

    def forward(self, x):
        return x

class DummyLayerNorm(nn.Module):
    def __init__(self,cfg):
        super.__init__()

    def forward(self, x):
        pass