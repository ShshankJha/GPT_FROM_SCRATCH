"""
PyTorch version of the tests for the tokeniser, token embedding and positional embedding.

How to run (from the folder your code is in):
    python test_embeddings_torch.py

Before you run it:
  1. Change MODULE below to the name of your .py file (without .py).
  2. Change TOK_PATH to where your trained tokeniser .json file is.

What the tests expect from your classes:
  Tokeniser(path)                          .vocab_size, .id_eot, .encoder(text), .decode(ids)
  Embedding_layer(vocab_size, dimensions)   an nn.Module; layer(ids): ids (B, T) long tensor -> (B, T, d)
  Positional_Encoding(chunk_size=256, dimensions=128)
                                            an nn.Module; layer(T): T = number of tokens -> (T, d)
Each layer should register its table as ONE nn.Parameter (that's how training finds it).
Call layers like functions, layer(x), which runs your forward method.
"""

import importlib
from pathlib import Path

import torch
import torch.nn as nn

MODULE = "model"                 # <- your file name, without .py
TOK_PATH = Path("tok.json")      # <- your trained tokeniser file

V, D, MAX_T = 4096, 128, 256     # vocab size, dimensions, context window

m = importlib.import_module(MODULE)
torch.manual_seed(0)


# ---------- helpers ----------

def weight_table(layer):
    """The layer's one learnable table."""
    assert isinstance(layer, nn.Module), "the layer should be a subclass of nn.Module"
    params = list(layer.parameters())
    assert len(params) == 1, (f"expected exactly 1 nn.Parameter on this layer, found {len(params)} "
                              "(wrap your table in nn.Parameter so training can find it)")
    return params[0]


def random_ids(B=4, T=10):
    return torch.randint(0, V, (B, T))


# ---------- tokeniser (same as the NumPy version) ----------

def test_tokeniser_round_trip():
    tok = m.Tokeniser(TOK_PATH)
    text = "Once upon a time, there was a little dog named Max."
    ids = tok.encoder(text)
    assert all(isinstance(i, int) for i in ids), "encoder should return a list of ints"
    assert all(0 <= i < tok.vocab_size for i in ids), "every ID should be between 0 and vocab_size - 1"
    assert tok.decode(ids) == text, "decode(encoder(text)) should give back exactly the same text"


def test_tokeniser_end_of_text():
    tok = m.Tokeniser(TOK_PATH)
    assert isinstance(tok.id_eot, int), "id_eot should be an int (is the special token spelled right?)"
    assert tok.encoder("<|endoftext|>") == [tok.id_eot], "<|endoftext|> should encode to exactly one token: id_eot"


# ---------- token embedding ----------

def test_embedding_table_shape_and_scale():
    table = weight_table(m.Embedding_layer(V, D))
    assert table.shape == (V, D), f"table should be (vocab_size, dimensions) = {(V, D)}, got {tuple(table.shape)}"
    assert table.requires_grad, "the table should be trainable (requires_grad=True), which nn.Parameter gives you"
    assert abs(table.mean().item()) < 0.001, f"mean should be about 0, got {table.mean().item():.4f}"
    assert 0.019 < table.std().item() < 0.021, f"std should be about 0.02, got {table.std().item():.4f}"


def test_embedding_forward_shape():
    out = m.Embedding_layer(V, D)(random_ids(B=4, T=10))
    assert out.shape == (4, 10, D), f"(B, T) IDs should give (B, T, d) = (4, 10, {D}), got {tuple(out.shape)}"
    assert out.dtype == torch.float32, f"output should be float32, got {out.dtype}"


def test_embedding_rows_match_ids():
    emb = m.Embedding_layer(V, D)
    table = weight_table(emb)
    ids = random_ids(B=3, T=7)
    out = emb(ids)
    for b in range(3):
        for t in range(7):
            assert torch.equal(out[b, t], table[ids[b, t]]), \
                f"out[{b}, {t}] should be exactly row {ids[b, t].item()} of the table"


def test_embedding_same_token_same_vector():
    out = m.Embedding_layer(V, D)(torch.tensor([[42, 7, 42]]))
    assert torch.equal(out[0, 0], out[0, 2]), "the same token ID should always get the same vector"
    assert not torch.equal(out[0, 0], out[0, 1]), "different token IDs should get different vectors"


def test_embedding_forward_does_not_change_weights():
    emb = m.Embedding_layer(V, D)
    before = weight_table(emb).detach().clone()
    emb(random_ids())
    assert torch.equal(before, weight_table(emb)), "forward should only read the table, never change it"


def test_embedding_gradients_add_up_for_repeated_tokens():
    # This is the job np.add.at would do in NumPy. Autograd does it for you.
    emb = m.Embedding_layer(V, D)
    emb(torch.tensor([[42, 7, 42]])).sum().backward()
    grad = weight_table(emb).grad
    assert grad is not None, "no gradient reached the table: is it an nn.Parameter, and is forward using it?"
    assert torch.all(grad[42] == 2), "token 42 appears twice, so its row's gradient should be 2 everywhere"
    assert torch.all(grad[7] == 1), "token 7 appears once, so its row's gradient should be 1 everywhere"
    assert grad.abs().sum() == 3 * D, "rows of tokens that weren't used should get zero gradient"


# ---------- positional embedding ----------

def test_position_table_shape():
    table = weight_table(m.Positional_Encoding(chunk_size=MAX_T, dimensions=D))
    assert table.shape == (MAX_T, D), f"position table should be (chunk_size, dimensions) = {(MAX_T, D)}, got {tuple(table.shape)}"
    assert table.requires_grad, "the position table should be trainable too"


def test_position_forward_full_chunk():
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    out = pos(MAX_T)
    assert out.shape == (MAX_T, D), f"pos(256) should give (256, {D}), got {tuple(out.shape)}"
    assert torch.equal(out, weight_table(pos)), "pos(256) should give back rows 0 to 255, in order"


def test_position_forward_short_chunk():
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    out = pos(5)
    assert out.shape == (5, D), f"pos(5) should give (5, {D}), got {tuple(out.shape)}"
    assert torch.equal(out, weight_table(pos)[:5]), "pos(5) should give rows 0 to 4 of the table"


def test_position_forward_too_long_raises():
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    try:
        pos(MAX_T + 44)
    except Exception:
        return
    raise AssertionError("pos(300) should raise an error: there are no rows past 255 "
                         "(careful: slicing past the end quietly gives you fewer rows)")


def test_position_forward_does_not_change_weights():
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    before = weight_table(pos).detach().clone()
    pos(MAX_T)
    assert torch.equal(before, weight_table(pos)), "forward should only read the position table, never change it"


def test_position_gradients_only_for_used_rows():
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    pos(5).sum().backward()
    grad = weight_table(pos).grad
    assert grad is not None, "no gradient reached the position table"
    assert torch.all(grad[:5] == 1), "rows 0 to 4 were used, so their gradient should be 1"
    assert torch.all(grad[5:] == 0), "rows 5 and up weren't used, so their gradient should be 0"


# ---------- both together: the whole embedding stage ----------

def test_combined_shape_and_values():
    emb = m.Embedding_layer(V, D)
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    E, P = weight_table(emb), weight_table(pos)
    ids = random_ids(B=2, T=6)
    x = emb(ids) + pos(6)
    assert x.shape == (2, 6, D), f"(B, T, d) + (T, d) should give (2, 6, {D}), got {tuple(x.shape)}"
    for b in range(2):
        for t in range(6):
            assert torch.allclose(x[b, t], E[ids[b, t]] + P[t]), \
                f"x[{b}, {t}] should equal token row {ids[b, t].item()} + position row {t}"


def test_combined_same_token_different_positions():
    emb = m.Embedding_layer(V, D)
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    x = emb(torch.tensor([[42, 7, 99, 42]])) + pos(4)      # "the dog saw the"
    assert not torch.allclose(x[0, 0], x[0, 3]), "the same token at positions 0 and 3 should end up as different vectors"


def test_combined_same_token_same_position_different_chunks():
    emb = m.Embedding_layer(V, D)
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    x = emb(torch.tensor([[42, 7], [42, 99]])) + pos(2)
    assert torch.allclose(x[0, 0], x[1, 0]), "the same token at the same position should match across chunks"


def test_combined_position_gradient_sums_over_batch():
    # Position rows are shared by every chunk, so their gradients add up across the batch.
    emb = m.Embedding_layer(V, D)
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    (emb(random_ids(B=3, T=4)) + pos(4)).sum().backward()
    grad = weight_table(pos).grad
    assert torch.all(grad[:4] == 3), "with 3 chunks sharing rows 0 to 3, each of those rows should get gradient 3"


# ---------- runner ----------

if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    passed = 0
    for name, fn in tests:
        if "tokeniser" in name and not TOK_PATH.exists():
            print(f"SKIP  {name}  (no tokeniser file at {TOK_PATH})")
            continue
        try:
            fn()
            print(f"PASS  {name}")
            passed += 1
        except Exception as e:
            print(f"FAIL  {name}\n      {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)} passed")
