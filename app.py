import streamlit as st
import tensorflow as tf

from common import MODEL_PATH, build_tokenizer, generate, next_word_probs

st.set_page_config(page_title="Quote Next-Word Predictor", page_icon="💬")


@st.cache_resource(show_spinner="Loading model...")
def load():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    tok, _ = build_tokenizer()
    return model, tok, model.input_shape[1]


model, tok, max_len = load()

st.title("Quote Next-Word Predictor")
st.caption("LSTM trained on ~3,000 famous quotes. Type the start of a sentence.")

text = st.text_input("Seed text", "a person should")
c1, c2, c3 = st.columns(3)
n_words = c1.slider("Words to generate", 1, 30, 8)
temperature = c2.slider("Temperature", 0.0, 1.5, 0.5, 0.1,
                        help="0 = always the most likely word; higher = more varied")
top_k = c3.slider("Top-k sampling", 1, 50, 5)

if st.button("Predict", type="primary") and text.strip():
    probs = next_word_probs(model, tok, text, max_len)
    top = probs.argsort()[-5:][::-1]
    st.subheader("Top 5 next words")
    st.table({"word": [tok.index_word.get(int(i), "?") for i in top],
              "probability": [f"{probs[i]:.1%}" for i in top]})
    st.subheader("Generated text")
    st.write(generate(model, tok, text, max_len, n_words, temperature, top_k))
