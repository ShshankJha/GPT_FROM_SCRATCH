from Classes import * 

class GPT(nn.Module):
    def __init__(self, CFG):
        super().__init__()
        self.Embedding = torch.nn.Embedding(CFG["Vocab_Size"], CFG["emb_dim"])
        self.Positional = torch.nn.Embedding(CFG["Context_Size", CFG["emb_dim"]])
        self.DropOut = Dropout(CFG)

        self.trf = nn.Sequential(*[TransformerBlock(CFG) for _ in range(CFG["n_layer"])])

        self.final_norm = LayerNormalisation(CFG)
        self.out_head = nn.Linear(CFG["emb_dim"], CFG["vocab_size"])

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embed = self.Embedding(in_idx)

        pos_emb = self.pos_emb(torch.arange(seq_len, device=in_idx.device))

        x = tok_embed + pos_emb
        x = self.DropOut(x)
        x = self.trf(x)
        x = self.final_norm(x)
        logit = self.out_head(x)

        return logit








if __name__ == "__main__":

    GPT_CONFIG = {
        "Vocab_Size" : 4096,
        "Context_size": 256,
        "emb_dim": 128,
        "stride" : 128, 
        "n_layers": 12, 
        "drop_rate": 0.2,
        "qkv_bias": False,
        "TokenPath": "/Users/shshankj/Desktop/dev/LLMFromScratch/BPE.tokenizer.json",
        "DataPath" : "/Users/shshankj/Desktop/dev/LLMFromScratch/data/snippet.txt",
        "shuffle" : True,
        "drop_last" : True, 
        "num_worker": 0,
        "grad" : False, 
    }


