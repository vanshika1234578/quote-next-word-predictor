"""Test lstm_model.h5 on the 10% hold-out the notebook used (validation_split=0.1).

Keras' validation_split takes the LAST 10% of samples, which the model never
trained on, so it works as a held-out test set.
Run:  python evaluate_model.py
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

from common import MODEL_PATH, build_tokenizer, generate

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
max_len = model.input_shape[1]
tok, quotes = build_tokenizer()

seqs = tok.texts_to_sequences(quotes)
xs, ys = [], []
for s in seqs:
    for i in range(1, len(s)):
        xs.append(s[:i])
        ys.append(s[i])
n = len(xs)
print(f"total samples: {n}  (notebook had 85271), max_len: {max_len}")

split = int(n * 0.9)
x_te = pad_sequences([x[-max_len:] for x in xs[split:]], maxlen=max_len, padding="pre")
y_te = np.array(ys[split:])
print(f"held-out samples: {len(y_te)}")

probs = model.predict(x_te, batch_size=256, verbose=1)
top5 = np.argsort(probs, axis=1)[:, -5:]
top1 = probs.argmax(axis=1)
p_true = probs[np.arange(len(y_te)), y_te]
loss = float(-np.mean(np.log(p_true + 1e-12)))

print(f"\nTop-1 accuracy : {np.mean(top1 == y_te):.2%}")
print(f"Top-5 accuracy : {np.mean([y in r for y, r in zip(y_te, top5)]):.2%}")
print(f"Cross-entropy  : {loss:.3f}")
print(f"Perplexity     : {np.exp(loss):.0f}")

print("\nSample generations:")
for seed in ["a person should", "life is", "the world", "love is not"]:
    print(" -", generate(model, tok, seed, max_len, n_words=8, temperature=0.8, seed=0))
