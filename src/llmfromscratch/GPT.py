# Originally I was going to make the whole thign from scratch however the return on investment was not there. 
# as I would not learn how to acc use the real libaries like PyTorch. So decicded not to continue with this 
# and instead will come abck to this as side project in the future to understand back propagation much more deeply.

import numpy as np 
from tokenizers import Tokenizer
from pathlib import Path 


class Tokeniser: 
    def __init__(self, path):
            self.tokeniser = Tokenizer.from_file(str(path))
            self.vocab_size = self.tokeniser.get_vocab_size()
            self.id_eot = self.tokeniser.token_to_id("<|endoftext|>")
            
    def encoder(self, chunk):
          return self.tokeniser.encode(chunk).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids)

class Embedding_layer:
      # this embeds the the whole vocab_size (4096) from the tokeniser with a 128 dimension vector
      def __init__(self, vocab_size, dimensions):
            self.embeddings = np.random.randn(vocab_size,dimensions) * 0.02
            self.input = None 
            
      # this returns the embedding of a particular token/input, so we have to use decod   
      def forward(self, input): 
            self.input = input
            return self.embeddings[input] 

      def backward():
            pass

class Positional_Encoding:
    def __init__(self, chunk_size = 256, dimensions=128):
        self.Encodding = np.random.randn(chunk_size, dimensions) * 0.02
        self.indexEI = None
        self.T = None # number of tokesn 

    def EncoddingIndex(self, index):
          self.indexEI = index
          return self.Encodding[index]

    def forward(self, T): # returns the first T tokens
        result = self.Encodding[:T] 
        if len(result) == T+1: 
            return result 
        else:
            return self.Encodding[:T+1]
          
              

class MultiHeadAttention:
      def __init__(self):
                  pass  

class LayerNormalisation:
       def __init__(self):
                   pass  

class FeedForward:
       def __init__(self):
                   pass  

class Linear:
    def __init__(self):
        pass 

class Relu:
    def __init__(self):
        pass        

class Softmax:
    def __init__(self):
        self.softmax_out = None 

    def forward(self, x):
          max_logit = np.max(x, axis = -1, keepdims= True)

          self.softmax_out = np.exp(x - max_logit)/ np.sum(np.exp(x - max_logit)) 

          return self.softmax_out

class CrossEntrophyLoss:
      def __init__(self):
            self.logit_flat = None 
            self.labels_flat = None  
            
      def forward(self, logit, labels):
            assert len(logit.shape) == 3
            B, V, T = logit.shape


class Transformer:
    def __init__(self):
        pass 
