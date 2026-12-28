import torch 
import math
from pathlib import *
from tokenizers import Tokenizer
import time
from src.llmfromscratch.GPTFINAL import *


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

if __name__ == "__main__": 

    # my broken code 
    """
    model = GPT(GPT_CONFIG)
    start = time.time()
    weights = torch.load(Path.cwd()/"gpt_tinystories.pt", weights_only=False)
    model.load_state_dict(weights['model'])
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    end = time.time()
    print(f"loadtime: {end-start}")
    model.eval()

    encoder = Tokenizer.from_file(str(GPT_CONFIG["TokenPath"]))
    encoded = encoder.encode("Once upon a time").ids
    encoded_tensor = torch.tensor(encoded).unsqueeze(0).to(device)   

    out = GenerateText(model, encoded_tensor, 1000, GPT_CONFIG["Context_size"])
    print(encoder.decode(out[0].tolist()))
    """

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    #ckpt contains two things the config of the model and the model/weights
    start = time.time()
    ckpt = torch.load(Path.cwd() / "gpt_tinystories.pt", map_location=device)
    cfg = ckpt["config"]                       # use the config saved WITH the weights


    model = GPT(cfg)                           # same shape as the model you trained
    model.load_state_dict(ckpt["model"])       # ← the weights are inside "model"
    model.to(device)                           # ← move the model to the GPU
    model.eval()
    print(f"load time: {time.time() - start:.2f}s")

    encoder = Tokenizer.from_file(str(cfg["TokenPath"]))
    encoded = encoder.encode("Once upon a time").ids
    encoded_tensor = torch.tensor(encoded).unsqueeze(0).to(device)

    out = GenerateText(model, encoded_tensor, 1000, cfg["Context_size"])
    print(encoder.decode(out[0].tolist()))
