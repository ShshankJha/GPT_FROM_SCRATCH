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
    def __init__(self,text, path, batch_size, max_length, stride, shuffle=True, drop_last=True, num_worker=0):
        self.path = path
        self.NumBatch = batch_size
        self.ContextWin = max_length
        self.WindowSlider = stride
        self.shuffle = shuffle
        self.Drop = drop_last
        self.NumWorker = num_worker
        self.dataset = DatasetGen(text, path, max_length=max_length, stride=stride)

    def dataloader(self):
        Dataloader = DataLoader(
            dataset= self.dataset,
            batch_size= self.NumBatch,
            shuffle=self.shuffle,
            drop_last= self.Drop,
            num_workers= self.NumWorker
        )
        return Dataloader

class embedding(nn.modules):
    def __init__(self, voacb_Size, context_window, dimension):
        super().__init__()
        self.token_embedding_layer = torch.nn.Embedding(voacb_Size,dimension) #4096 x 128
        self.positional_embedding_layer = torch.nn.Embedding(context_window, dimension) #256 x128
        self.embedding = None

    def Embedding(self, ids): #ids input from token embedding layer 
        batches, tokens = ids.shape # 32, 256
        #replaces each token with a vector [32, 256, 128]
        token_embedding = self.token_embedding_layer(ids) 

        #Just makes a vector 0-128 and places this in the same location as ids
        position = torch.arange(tokens, device= ids.device)

        # bassically a look up table [256, 128] 
        positional = self.positional_embedding_layer(position)

        return token_embedding + positional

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
        Query = VectorEmbedding @ self.Q_Matrix
        Keys = VectorEmbedding @ self.K_Matrix
        Values = VectorEmbedding @ self.V_Matrix

        Scores = Query @ Keys.T
        K_colm = Keys.shape[-1]
        temp = Scores / K_colm**0.5
        causal_mask = torch.triu(torch.ones(temp.size(-1), temp.size(-1), dtype=torch.bool, device= temp.device), diagonal=1)
        masked_scores = temp.masked_fill(causal_mask, float("-inf"))
        AttentionScore = torch.softmax(masked_scores, dim=-1)

        context_vector = AttentionScore @ Values

        return context_vector

class LayerNorm(nn.Module):
    def __init__(self, emb_dim = 128):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(emb_dim))
        self.shift = torch.nn.Parameter(torch.zeros(emb_dim))
        self.eps = 1e-5

    def forward(self, ids):
        mean = ids.mean(dim = -1, keepdim = True)
        variance = ids.var(dim=-1, keepdim = True, unbiased = False)
        x = (ids - mean) / torch.sqrt(variance + self.eps)
        return self.scale * x + self.shift

class FeedForward(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


if __name__ == "__main__":
     Tokeniser_path = "/Users/shshankj/Desktop/dev/LLMFromScratch/BPE.tokenizer.json"

