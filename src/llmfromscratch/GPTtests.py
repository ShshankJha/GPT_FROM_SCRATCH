"""
These test cases were provide by claude to help ensure I was actually progressing in the right direction. 

Tests for the tokeniser, token embedding and positional embedding.

How to run (from the folder your code is in):
    python test_embeddings.py

Before you run it:
  1. Change MODULE below to the name of your .py file (without .py).
  2. Change TOK_PATH to where your trained tokeniser .json file is.

What the tests expect from your classes:
  Tokeniser(path)                         .vocab_size, .id_eot, .encoder(text), .decode(ids)
  Embedding_layer(vocab_size, dimensions)  .forward(ids)  ids shape (B, T) -> (B, T, d)
  Positional_Encoding(chunk_size=256, dimensions=128)
                                           .forward(T)    T = number of tokens -> (T, d)
Each class should keep its weight table as a float array attribute (any name).
"""

import importlib
from pathlib import Path

import numpy as np

MODULE = "GPT"                 # <- your file name, without .py
TOK_PATH = Path("/Users/shshankj/Desktop/dev/LLMFromScratch/BPE.tokenizer.json")      # <- your trained tokeniser file

V, D, MAX_T = 4096, 128, 256     # vocab size, dimensions, context window

m = importlib.import_module(MODULE)
np.random.seed(0)


# ---------- helpers ----------

def weight_table(layer):
    """Find the layer's weight table: the 2D float array stored on it."""
    for value in vars(layer).values():
        if isinstance(value, np.ndarray) and value.ndim == 2 and value.dtype.kind == "f":
            return value
    raise AssertionError("couldn't find a 2D float weight table on this layer")


def random_ids(B=4, T=10):
    return np.random.randint(0, V, size=(B, T))


# ---------- tokeniser ----------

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
    emb = m.Embedding_layer(V, D)
    table = weight_table(emb)
    assert table.shape == (V, D), f"table should be (vocab_size, dimensions) = {(V, D)}, got {table.shape}"
    assert abs(table.mean()) < 0.001, f"mean should be about 0, got {table.mean():.4f}"
    assert 0.019 < table.std() < 0.021, f"std should be about 0.02, got {table.std():.4f}"


def test_embedding_forward_shape():
    emb = m.Embedding_layer(V, D)
    out = emb.forward(random_ids(B=4, T=10))
    assert out.shape == (4, 10, D), f"(B, T) IDs should give (B, T, d) = (4, 10, {D}), got {out.shape}"


def test_embedding_rows_match_ids():
    emb = m.Embedding_layer(V, D)
    table = weight_table(emb)
    ids = random_ids(B=3, T=7)
    out = emb.forward(ids)
    for b in range(3):
        for t in range(7):
            assert np.array_equal(out[b, t], table[ids[b, t]]), \
                f"out[{b}, {t}] should be exactly row {ids[b, t]} of the table"


def test_embedding_same_token_same_vector():
    emb = m.Embedding_layer(V, D)
    ids = np.array([[42, 7, 42]])
    out = emb.forward(ids)
    assert np.array_equal(out[0, 0], out[0, 2]), "the same token ID should always get the same vector"
    assert not np.array_equal(out[0, 0], out[0, 1]), "different token IDs should get different vectors"


def test_embedding_forward_does_not_change_weights():
    emb = m.Embedding_layer(V, D)
    before = weight_table(emb).copy()
    emb.forward(random_ids())
    assert np.array_equal(before, weight_table(emb)), "forward should only read the table, never change it"


def test_embedding_saves_ids_for_backward():
    emb = m.Embedding_layer(V, D)
    ids = random_ids()
    emb.forward(ids)
    saved = [v for v in vars(emb).values() if isinstance(v, np.ndarray) and v.dtype.kind in "iu"]
    assert any(np.array_equal(s, ids) for s in saved), "forward should store the IDs it was given (backward needs them)"


# ---------- positional embedding ----------

def test_position_table_shape():
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    table = weight_table(pos)
    assert table.shape == (MAX_T, D), f"position table should be (chunk_size, dimensions) = {(MAX_T, D)}, got {table.shape}"


def test_position_forward_full_chunk():
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    table = weight_table(pos)
    out = pos.forward(MAX_T)
    assert out.shape == (MAX_T, D), f"forward(256) should give (256, {D}), got {out.shape}"
    assert np.array_equal(out, table), "forward(256) should give back rows 0 to 255, in order"


def test_position_forward_short_chunk():
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    table = weight_table(pos)
    out = pos.forward(5)
    assert out.shape == (5, D), f"forward(5) should give (5, {D}), got {out.shape}"
    assert np.array_equal(out, table[:5]), "forward(5) should give rows 0 to 4 of the table"


def test_position_forward_too_long_raises():
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    try:
        pos.forward(MAX_T + 44)
    except Exception:
        return
    raise AssertionError("forward(300) should raise an error: there are no rows past 255 "
                         "(careful: NumPy slicing past the end quietly gives you fewer rows)")


def test_position_forward_does_not_change_weights():
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    before = weight_table(pos).copy()
    pos.forward(MAX_T)
    assert np.array_equal(before, weight_table(pos)), "forward should only read the position table, never change it"


# ---------- both together: the whole embedding stage ----------

def test_combined_shape_and_values():
    emb = m.Embedding_layer(V, D)
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    E, P = weight_table(emb), weight_table(pos)
    ids = random_ids(B=2, T=6)
    x = emb.forward(ids) + pos.forward(6)
    assert x.shape == (2, 6, D), f"(B, T, d) + (T, d) should give (2, 6, {D}), got {x.shape}"
    for b in range(2):
        for t in range(6):
            assert np.allclose(x[b, t], E[ids[b, t]] + P[t]), \
                f"x[{b}, {t}] should equal token row {ids[b, t]} + position row {t}"


def test_combined_same_token_different_positions():
    emb = m.Embedding_layer(V, D)
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    ids = np.array([[42, 7, 99, 42]])               # "the dog saw the"
    x = emb.forward(ids) + pos.forward(4)
    assert not np.allclose(x[0, 0], x[0, 3]), "the same token at positions 0 and 3 should end up as different vectors"


def test_combined_same_token_same_position_different_chunks():
    emb = m.Embedding_layer(V, D)
    pos = m.Positional_Encoding(chunk_size=MAX_T, dimensions=D)
    ids = np.array([[42, 7], [42, 99]])
    x = emb.forward(ids) + pos.forward(2)
    assert np.allclose(x[0, 0], x[1, 0]), "the same token at the same position should match across chunks"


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