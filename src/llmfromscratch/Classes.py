import torch 
import math
from torch.utils.data import dataset, DataLoader
from torch.nn.functional import softmax
from torch import nn

from pathlib import *
from tokenizers import Tokenizer

class Tokeniser: 
    def __init__(self, path ):
            self.tokeniser = Tokenizer.from_file(str(path))
            self.vocab_size = self.tokeniser.get_vocab_size()
            self.id_eot = self.tokeniser.token_to_id("<|endoftext|>")
            
    def encoder(self, chunk):
          return self.tokeniser.encode(chunk).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids)

class DatasetGen:
    def __init__(self, txt, tokenmaker_path, max_length, stride):
        self.input_ids = []     # input token 
        self.target_ids = []    # indexed prediction

        tokeniser = Tokeniser(tokenmaker_path)      
        token_ids = tokeniser.encoder(txt)

        for i in range(0, len(token_ids)- max_length, stride):
            input_chunk = token_ids[i: i+max_length]
            target_chunk = token_ids[i+1 : i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, index): #returns all the rows
        return self.input_ids[index], self.target_ids[index] 

class Data:
    def __init__(self, cfg):
        with open(cfg["DataPath"], "r", encoding= "utf-8") as f:
            raw_text = f.read()

        self.TokenPath = cfg["TokenPath"]
        self.NumBatch = cfg["batch"]
        self.ContextWin = cfg["Context_size"]
        self.WindowSlider = cfg["stride"]
        self.shuffle = cfg['shuffle']
        self.Drop = cfg['drop_last']
        self.NumWorker = cfg['num_worker']
        self.dataset = DatasetGen(raw_text[:1000000], cfg["TokenPath"], cfg["Context_size"], self.WindowSlider)

    def dataloader(self):
        Dataloader = DataLoader(
            dataset= self.dataset,
            batch_size= self.NumBatch,
            shuffle=self.shuffle,
            drop_last= self.Drop,
            num_workers= self.NumWorker
        )
        return Dataloader

class CasualAttention(nn.Module):
    def __init__(self, dim_in, dim_out, grad = False, dropout = 0.5):
        super().__init__()
        #Query
        self.Q_Matrix = torch.nn.Parameter(torch.randn(dim_in, dim_out) * 0.02, requires_grad= grad)
        #Keys
        self.K_Matrix = torch.nn.Parameter(torch.randn(dim_in, dim_out) * 0.02, requires_grad= grad)
        #Values
        self.V_Matrix = torch.nn.Parameter(torch.randn(dim_in, dim_out) * 0.02, requires_grad= grad)
        #Causal Mask
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, VectorEmbedding):
        Query = VectorEmbedding @ self.Q_Matrix
        Keys = VectorEmbedding @ self.K_Matrix
        Values = VectorEmbedding @ self.V_Matrix

        Scores = Query @ Keys.transpose(-2,-1)
        K_colm = Keys.shape[-1]
        temp = Scores / K_colm**0.5
        causal_mask = torch.triu(torch.ones(temp.size(-1), temp.size(-1), dtype=torch.bool, device= temp.device), diagonal=1)
        masked_scores = temp.masked_fill(causal_mask, float("-inf"))
        AttentionScore = torch.softmax(masked_scores, dim=-1)

        context_vector = AttentionScore @ Values

        return context_vector # (batches, 256, 128)

class Dropout(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.p = cfg["drop_rate"]          # e.g. 0.1 means drop 10% of the numbers

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x                       # evaluation or generation: do nothing

        keep = (torch.rand_like(x) > self.p).float()   # 1 = keep, 0 = drop, chosen at random
        return x * keep / (1 - self.p)                 # scale up the survivors

class LayerNormalisation(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(cfg["emb_dim"]))
        self.shift = torch.nn.Parameter(torch.zeros(cfg["emb_dim"]))
        self.eps = 1e-5

    def forward(self, x):
        mean = x.mean(dim = -1, keepdim = True)
        variance = x.var(dim=-1, keepdim = True, unbiased=False)
        x = (x - mean) / torch.sqrt(variance + self.eps)
        return self.scale * x + self.shift

class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2/math.pi) * (x + 0.044715 * (x**3))))

class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(cfg["emb_dim"], cfg["emb_dim"]*4),
            GELU(), 
            nn.Linear(4*cfg["emb_dim"], cfg["emb_dim"])
        )

    def forward(self, x):
        return self.layer(x)

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attention = CasualAttention(
            dim_in= cfg["emb_dim"],
            dim_out= cfg["emb_dim"],
            grad = cfg["grad"],
            dropout= cfg["drop_rate"]
        )

        self.ff = FeedForward(cfg)
        self.norm1 = LayerNormalisation(cfg)
        self.norm2 = LayerNormalisation(cfg)
        self.dropout = Dropout(cfg)

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.attention(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.dropout(x)
        x = shortcut + x

        return x




