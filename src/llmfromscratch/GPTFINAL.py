import torch 
from torch.utils.data import dataset, DataLoader
from torch.nn.functional import softmax
from torch import nn

from pathlib import *
from tokenizers import Tokenizer

class Tokeniser: 
    def __init__(self, path):
            self.tokeniser = Tokenizer.from_file(str(path))
            self.vocab_size = self.tokeniser.get_vocab_size()
            self.id_eot = self.tokeniser.token_to_id("<|endoftext|>")
            
    def encoder(self, chunk):
          return self.tokeniser.encode(chunk).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids)

class Data:
    def __init__(self,):

        pass

    def forward(self,):
        pass

class CasualAttention(nn.Module):
    def __init__(self, dim_in, dim_out, grad = False, dropout = 0.5):
        super().__init__()
        #Query
        self.Q_Matrix = torch.nn.Parameter(torch.randn(dim_in, dim_out), requires_grad= grad)
        #Keys
        self.K_Matrix = torch.nn.Parameter(torch.randn(dim_in, dim_out), requires_grad= grad)
        #Values
        self.V_Matrix = torch.nn.Parameter(torch.randn(dim_in, dim_out), requires_grad= grad)
        #Causal Mask
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, VectorEmbedding):
        Query = VectorEmbedding @ Q_Matrix
        Keys = VectorEmbedding @ K_Matrix
        Values = VectorEmbedding @ V_Matrix

        Scores = Query @ Keys.T
        K_colm = Keys.shape[-1]
        temp = Scores / K_colm**0.5
        causal_mask = torch.triu(torch.ones(temp.size(-1), temp.size(-1), dtype=torch.bool, device= temp.device), diagonal=1)
        masked_scores = temp.masked_fill(causal_mask, float("-inf"))
        AttentionScore = torch.softmax(masked_scores, dim=-1)

        context_vector = AttentionScore @ Values

        return context_vector

if __name__ == "__main__":
     Tokeniser_path = "/Users/shshankj/Desktop/dev/LLMFromScratch/BPE.tokenizer.json"

     