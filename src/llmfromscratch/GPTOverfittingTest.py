import matplotlib.pyplot as plt
import torch
from tokenizers import Tokenizer
from Classes import * 

class GPT(nn.Module):
    def __init__(self, CFG):
        super().__init__()
        self.Embedding = torch.nn.Embedding(CFG["Vocab_Size"], CFG["emb_dim"])
        self.Positional = torch.nn.Embedding(CFG["Context_size"], CFG["emb_dim"])
        self.DropOut = Dropout(CFG)

        self.trf = nn.Sequential(*[TransformerBlock(CFG) for _ in range(CFG["n_layers"])])

        self.final_norm = LayerNormalisation(CFG)
        self.out_head = nn.Linear(CFG["emb_dim"], CFG["Vocab_Size"])

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embed = self.Embedding(in_idx)

        pos_emb = self.Positional(torch.arange(seq_len, device=in_idx.device))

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
        "n_layers": 4, 
        "drop_rate": 0.0,
        "qkv_bias": False,
        "TokenPath": "/Users/shshankj/Desktop/dev/LLMFromScratch/BPE.tokenizer.json",
        "DataPath" : "/Users/shshankj/Desktop/dev/LLMFromScratch/data/train_clean.txt",
        "shuffle" : True,
        "drop_last" : True, 
        "num_worker": 0,
        "grad" : True, 
        "batch" : 8
    }

    
    torch.manual_seed(612)
    loader = Data(GPT_CONFIG).dataloader()
    model = GPT(GPT_CONFIG)

    train, test = next(iter(loader))
    print(train.shape, test.shape)

    logits = model(train)
    print(logits.shape)

    loss = torch.nn.functional.cross_entropy(logits.flatten(0,1), test.flatten())
    print(loss.item())

    #checking all parameters workin
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(total, trainable)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losslog = []
    stepslog = []

    for step in range(160):
        logits = model(train)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), test.flatten())
        

        optimizer.zero_grad()   # wipe the previous step's gradients
        loss.backward()         # autograd works out which way to nudge every weight
        optimizer.step()        # nudge every weight a little in that direction
        

        if step % 25 == 0:
            print(step, loss.item())
            losslog.append(round(float(loss.item()),2))
            stepslog.append(step)

    plt.plot(stepslog, losslog)
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.title("Overfitting one batch")
    plt.show()
    plt.close()

    def generate_text_simple(model, idx, max_new_tokens, context_size):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -context_size:]
            with torch.no_grad():
                logits = model(idx_cond)

            logits = logits[:,-1,:]
            probas = torch.softmax(logits, dim=-1)
            idx_next = torch.argmax(probas, dim=-1, keepdim=True)
            idx = torch.cat((idx, idx_next), dim=-1)

        return idx

    start_context = "You are short"
    encoder = Tokenizer.from_file(str(GPT_CONFIG["TokenPath"]))
    encoded = encoder.encode(start_context).ids
    print("encoded:", encoded)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    print(f"encoded_tensor.shape: {encoded_tensor.shape}")

    model.eval()
    out = generate_text_simple(
        model=model,
        idx = encoded_tensor,
        max_new_tokens= 100,
        context_size= GPT_CONFIG["Context_size"]
    )

    print(out)

    print(encoder.decode(out[0].tolist()))