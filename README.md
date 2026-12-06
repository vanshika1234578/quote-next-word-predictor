# Quote Next-Word Predictor (RNN vs LSTM)

Next-word prediction on ~3,000 famous quotes using a SimpleRNN and an LSTM (Keras/TensorFlow).

![App screenshot](images/demo.png)

## Files
- `RNN_project-2.ipynb` – preprocessing, tokenisation, training of both models
- `lstm_model.h5` – trained LSTM
- `qoute_dataset.csv` – dataset
- `common.py` – tokenizer rebuild + generation helpers
- `evaluate_model.py` – held-out test (top-1/top-5 accuracy, perplexity)
- `app.py` – Streamlit demo

## Run
```
python3.11 -m venv rnn_env
source rnn_env/bin/activate
pip install -r requirements.txt
python evaluate_model.py
python -m streamlit run app.py
```

## Deploy
Push to GitHub, then at share.streamlit.io select the repo and set `app.py` as the main file.

## Notes
The model overfits (about 11% validation accuracy). Ideas: cap sequence length (~40), add dropout, early stopping, sparse labels, pretrained embeddings.
