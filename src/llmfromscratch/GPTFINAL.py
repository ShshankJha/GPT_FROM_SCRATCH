import matplotlib.pyplot as plt
import torch
from tokenizers import Tokenizer
from Classes import * 
from pathlib import *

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

def GenerateText(model, idx, max_new_token, context_size):
    for _ in range(max_new_token):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)

        logits = logits[:,-1,:]
        probas = torch.softmax(logits, dim = -1)
        idx_next = torch.argmax(probas, dim=-1, keepdim= True)
        idx = torch.cat((idx, idx_next), dim=-1)

    return idx

@torch.no_grad()
def evaluate(model, loader, device, n_batches=20):
    model.eval()
    losses = []
    for i, (x, y) in enumerate(loader):
        if i == n_batches:
            break
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses.append(torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten()).item())
    model.train()
    return sum(losses) / len(losses)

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
        "TrainPath": "/Users/shshankj/Desktop/dev/LLMFromScratch/data/train_clean.txt",
        "ValPath": "/Users/shshankj/Desktop/dev/LLMFromScratch/data/val_clean.txt",
        "shuffle" : True,
        "drop_last" : True,                
        "num_worker": 0,
        "grad" : True, 
        "batch" : 32
    }

    torch.manual_seed(123)
    
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("using", device)

    model = GPT(GPT_CONFIG).to(device)     # the model has to move to the device too

    train_loader = Data(GPT_CONFIG, GPT_CONFIG["TrainPath"], max_char=1000000).dataloader()
    val_loader = Data(GPT_CONFIG, GPT_CONFIG["ValPath"], max_char=1000000).dataloader()
    print(len(train_loader), "training batches per epoch")

    # ---- 2. Model + optimiser ----
    model = GPT(GPT_CONFIG).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # ---- 3. Training loop ----
    max_steps, eval_every = 2000, 100
    train_log, val_log, val_steps = [], [], []
    step = 0
    while step < max_steps: 
        for x, y in train_loader:                    # a NEW batch every step
            x, y = x.to(device), y.to(device)

            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_log.append(loss.item())

            if step % eval_every == 0:               # ← validation goes HERE
                val_loss = evaluate(model, val_loader, device)
                val_log.append(val_loss)
                val_steps.append(step)
                print(f"step {step}: train {loss.item():.3f}  val {val_loss:.3f}")

            step += 1
            if step == max_steps:
                break    

    # plot the graphs    
    plt.plot(train_log, label="train", alpha=0.5)
    plt.plot(val_steps, val_log, label="validation")
    plt.xlabel("step"); plt.ylabel("loss"); plt.legend()
    plt.savefig("training.png")
    plt.show()

    torch.save({"model": model.state_dict(), "config": GPT_CONFIG}, "gpt_tinystories.pt")

    # ---- 5. Generate ----
    encoder = Tokenizer.from_file(str(GPT_CONFIG["TokenPath"]))
    encoded = encoder.encode("Once upon a time").ids
    encoded_tensor = torch.tensor(encoded).unsqueeze(0).to(device)   # ← .to(device) added
    model.eval()
    out = GenerateText(model, encoded_tensor, 1000, GPT_CONFIG["Context_size"])
    print(encoder.decode(out[0].tolist()))