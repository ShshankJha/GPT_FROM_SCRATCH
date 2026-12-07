import numpy as np 
from tokenizers import Tokenizer
from pathlib import Path 


class Tokeniser: 
    def __init__(self, path=tokeniser_path):
            self.tokeniser = Tokenizer.from_file(str(path))
            self.vocab_size = self.tokeniser.get_vocab_size()
            self.id_eot = self.tokeniser.token_to_id("<|endoftext|>")
            
    def encoder(self, chunk):
          return self.tokeniser.encode(chunk).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids)

class Embedding_layer:
      def __init__(self, vocab_size, dimensions):
            
            pass

class Positional_Encoding:
      def __init__(self):
            pass 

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
        pass 

class CrossEntrophyLoss: 
    def __init__(self):
        pass 

class Transformer:
    def __init__(self):
        pass 

class GPT:
    def __init__(self):
        pass       