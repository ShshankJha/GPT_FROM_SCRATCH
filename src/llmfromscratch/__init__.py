from GPT import *

Tokeniser_path = "/Users/shshankj/Desktop/dev/LLMFromScratch/BPE.tokenizer.json"

Token_maker = Tokeniser(Tokeniser_path)

test = "Hello World, I'll kill Vivien Tran!"

print(Token_maker.encoder(test))


