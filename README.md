# LLM From Scratch

A small GPT-style language model built from scratch in PyTorch and trained to write short children's stories.

Every part of the model is written by hand: token and position embeddings, causal self-attention, layer normalisation, GELU, the feed-forward network, shortcut connections and dropout. The only parts borrowed are the BPE tokeniser (Hugging Face `tokenizers`) and PyTorch's autograd for backpropagation.

The project follows Sebastian Raschka's *Build a Large Language Model (From Scratch)* (Manning, 2025), adapted to a different dataset, tokeniser and model size.

## The model

| Setting | Value |
|---|---|
| Vocabulary | 4,096 tokens (byte-level BPE, trained on the dataset) |
| Context length | 256 tokens |
| Embedding size | 128 |
| Transformer blocks | 4 |
| Attention | Single-head causal self-attention (multi-head is planned) |
| Feed-forward | 128 → 512 → 128, GELU (tanh approximation) |
| Normalisation | Pre-norm LayerNorm in each block, plus a final LayerNorm |
| Position encoding | Learned absolute position embeddings |
| Dropout | 0.0 (for the first runs) |
| Parameters | **1,811,200** |

Where the parameters are:

| Part | Parameters |
|---|---|
| Token embedding (4,096 × 128) | 524,288 |
| Position embedding (256 × 128) | 32,768 |
| 4 transformer blocks × 181,376 | 725,504 |
| — attention (W_q, W_k, W_v, no bias) | 49,152 per block |
| — feed-forward | 131,712 per block |
| — two LayerNorms | 512 per block |
| Final LayerNorm | 256 |
| Output head (128 → 4,096, with bias) | 528,384 |

### How a batch flows through it

```
token IDs (B, 256)
  → token embedding + position embedding       (B, 256, 128)
  → 4 × [ x + Attention(LayerNorm(x))
          x + FeedForward(LayerNorm(x)) ]      (B, 256, 128)
  → final LayerNorm
  → output head                                 (B, 256, 4096)  one score per vocabulary token
  → cross-entropy against the next token
```

## Data

**Dataset:** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), V2 (`TinyStoriesV2-GPT4`). That's short stories written by GPT-4 using a small vocabulary (Eldan & Li, 2023, [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)). The V2 files contain only GPT-4 stories. The original version also includes lower-quality GPT-3.5 stories.

- **Training:** the first ~180 MB of `TinyStoriesV2-GPT4-train.txt` (about 197,000 stories, roughly 46 million tokens). For a 1.8M-parameter model that's more than the common guide of about 20 training tokens per parameter.
- **Validation:** `TinyStoriesV2-GPT4-valid.txt`.
- **Format:** plain text, with stories separated by `<|endoftext|>` (token ID 0).

### Cleaning

The raw V2 text has garbled punctuation ("mojibake"): curly quotes and apostrophes saved in one text encoding and read back in another. For example, `day’s` appears as `dayâ€™s`. The training slice contained **756,425** of these sequences.

These are fixed with an ordered list of find-and-replace rules (longest patterns first, then the bare `â€` last). The `ftfy` library wasn't used: the closing quote `”` has lost its final byte in this file, so `ftfy` misreads `â€ ` (followed by a space) as a dagger `†` and swallows the space.

### Tokeniser

A 4,096-token byte-level BPE tokeniser, trained with Hugging Face `tokenizers` on the cleaned training stories.

- It's trained on the stories **split apart** (without the separator), so `<|endoftext|>` stays a single special token and never gets learned as pieces like `<|` and `endoftext`.
- Line breaks are kept. They become a token (shown as `Ċ`) and decode back to real line breaks, so the model can learn paragraphs.

## Project structure

```
LLMFromScratch/
├── BPE.tokenizer.json          # trained tokeniser
├── data/
│   ├── tinystories_train.txt   # raw training slice
│   ├── tinystories_validation.txt
│   ├── train_clean.txt         # cleaned training text
│   └── val_clean.txt           # cleaned validation text
└── src/llmfromscratch/
    ├── Classes.py              # Tokeniser, DatasetGen, Data, CasualAttention, Dropout,
    │                           # LayerNormalisation, GELU, FeedForward, TransformerBlock
    ├── GPTFINAL.py             # GPT model, evaluation, training loop, text generation
    ├── TrainingTokeniser.ipynb # data cleaning and tokeniser training
    ├── PyTorchLLMdataPrep.ipynb
    ├── PyTorchLLMAttentionMech.ipynb
    ├── GPTTransformerblock.ipynb
    └── PyTorchtests.py         # tests for the embedding layers
```

## Running it

Set up the environment with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

1. **Prepare the data.** Download the TinyStories V2 files into `data/`, then run `TrainingTokeniser.ipynb`. It cleans the text, writes `train_clean.txt` and `val_clean.txt`, and trains `BPE.tokenizer.json`.
2. **Train.** Set the paths in `GPT_CONFIG` inside `GPTFINAL.py`, then run:

   ```bash
   python src/llmfromscratch/GPTFINAL.py
   ```

   It trains on Apple Silicon (`mps`) when available, otherwise on the CPU. It prints the training and validation losses every 100 steps, saves a loss plot to `training.png`, and finishes by generating a short story from "Once upon a time".

While testing, the loaders read only the first part of each file (`max_chars`), so a run starts in seconds.

## Training setup

- **Optimiser:** AdamW, learning rate 1e-3
- **Batch:** 32 chunks of 256 tokens, sliding window with stride 128
- **Loss:** cross-entropy on next-token prediction
- **Validation:** average loss over 20 validation batches every 100 steps, with `model.eval()` and `torch.no_grad()`
- **Checkpoints:** weights and config saved with `torch.save` whenever the validation loss reaches a new low

## Results

### Sanity checks

**Starting loss:** 8.52. A model that knows nothing should score about ln(4,096) ≈ 8.32. The small extra comes from the random spread of the output head's starting weights. An expected value of about 8.49 is very close to what was measured.

**All weights trainable:** 1,811,200 total and 1,811,200 trainable.

**Overfitting one batch:** training repeatedly on a single batch of 8 × 256 tokens drove the loss to almost zero. That proves every part of the model is connected and learning.

| Step | 0 | 25 | 50 | 75 | 100 | 150 | 200 | 275 |
|---|---|---|---|---|---|---|---|---|
| Loss | 8.52 | 4.27 | 1.78 | 0.25 | 0.052 | 0.019 | 0.012 | 0.0073 |

![Overfitting one batch](src/llmfromscratch/OverfittingOneBatch.png)

### Full training run

*To be added: loss curves (`training.png`), the best validation loss, and sample stories.*

## Lessons from building it

- **Check the data before training on it.** An early test file had been saved as a Python list (`str(list)`), so the model faithfully learned to write `['`, `\n` and `\'` as literal text.
- **Overfit one batch first.** It's a 30-second test that catches broken wiring (frozen weights, wrong targets) before an hour-long run.
- **Training loss alone can't tell learning from memorising.** The gap between training and validation loss can.
- **Don't tokenise a huge file in one call.** Passing 180 MB to a single `encode()` call used over 100 GB of memory. Tokenising once, story by story, and saving the IDs avoids this.
- **Keep raw downloads untouched** in their own folder, and write anything derived from them somewhere else.

## Next steps

- [ ] Tokenise the training data once and save the token IDs to a file (`uint16`), instead of tokenising on every run
- [ ] Full training run with best-checkpoint saving
- [ ] `generate.py`: load a saved checkpoint and write stories without retraining
- [ ] Multi-head attention, compared against single-head on validation loss
- [ ] Better sampling: temperature and top-k instead of always picking the most likely token
- [ ] Learning-rate warm-up and decay, and gradient clipping
- [ ] Tie the output head to the token embedding (saves 524,288 parameters)
- [ ] Larger model trained on Colab

## Credits

- Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2025
- Ronen Eldan and Yuanzhi Li, *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* (2023). The dataset is licensed under CDLA-Sharing-1.0.
- Hugging Face [`tokenizers`](https://github.com/huggingface/tokenizers)