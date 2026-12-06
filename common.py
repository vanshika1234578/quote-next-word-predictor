"""Shared helpers: rebuilds the tokenizer exactly as in RNN_project-2.ipynb."""
import string
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

CSV_PATH = "qoute_dataset.csv"
MODEL_PATH = "lstm_model.h5"
VOCAB_SIZE = 10000

_TRANSLATOR = str.maketrans("", "", string.punctuation)


def clean(text: str) -> str:
    # Same as notebook: lowercase + strip string.punctuation (curly quotes stay).
    return text.lower().translate(_TRANSLATOR)


def build_tokenizer(csv_path: str = CSV_PATH):
    quotes = pd.read_csv(csv_path)["quote"].astype(str).apply(clean)
    tok = Tokenizer(num_words=VOCAB_SIZE)
    tok.fit_on_texts(quotes)
    return tok, quotes


def encode(tok, text: str, max_len: int):
    seq = tok.texts_to_sequences([clean(text)])[0]
    return pad_sequences([seq], maxlen=max_len, padding="pre")


def next_word_probs(model, tok, text: str, max_len: int):
    probs = np.asarray(model(encode(tok, text, max_len), training=False))[0].copy()
    probs[0] = 0.0  # index 0 is padding, never a word
    return probs / probs.sum()


def generate(model, tok, text: str, max_len: int, n_words=10,
             temperature=0.8, top_k=10, seed=None):
    rng = np.random.default_rng(seed)
    out = text
    for _ in range(n_words):
        p = next_word_probs(model, tok, out, max_len)
        last = tok.word_index.get(clean(out).split()[-1]) if out.strip() else None
        if last is not None and last < len(p):
            p[last] = 0.0  # don't repeat the previous word
            p /= p.sum()
        if temperature <= 0:
            idx = int(np.argmax(p))
        else:
            p = np.power(p + 1e-12, 1.0 / temperature)
            keep = np.argsort(p)[-top_k:]
            q = np.zeros_like(p)
            q[keep] = p[keep]
            q /= q.sum()
            idx = int(rng.choice(len(q), p=q))
        word = tok.index_word.get(idx)
        if not word:
            break
        out += " " + word
    return out
