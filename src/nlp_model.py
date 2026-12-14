"""BiLSTM symptom classifier. Exposes predict_text(text) -> (10,) probabilities.

The saved model (models/nlp/nlp.keras) holds the TextVectorization layer, so it takes raw
strings: input (None, 1) string, output (None, 10) softmax in config.CLASSES order.

Owner: Daniel Rice
"""
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers

from config import CLASSES, DATA_DIR, MODEL_DIR, NUM_CLASSES, SEED

MAX_TOKENS = 5000
SEQ_LEN = 40
EMBED_DIM = 100
MODEL_PATH = MODEL_DIR / "nlp" / "nlp.keras"

_model = None


def load_split(name):
    """Return (texts, labels) for data/processed/text_<name>.csv as a str array and an int array."""
    df = pd.read_csv(DATA_DIR / "processed" / f"text_{name}.csv")
    return df.text.astype(str).to_numpy(), df.label.to_numpy(dtype="int64")


def to_tensor(texts):
    """Turn a list or array of strings into the (n, 1) string tensor the model expects.
    Keras 3 rejects NumPy string arrays, so this always returns a tf.Tensor."""
    return tf.constant([[str(t)] for t in texts])


def make_vectorizer(train_texts):
    """Build a TextVectorization layer whose vocabulary comes from the train split only."""
    vectorizer = layers.TextVectorization(max_tokens=MAX_TOKENS, output_sequence_length=SEQ_LEN,
                                          name="vectorizer")
    vectorizer.adapt(tf.constant(list(train_texts)))
    return vectorizer


def glove_matrix(vectorizer, glove_path, dim=EMBED_DIM):
    """Return a (MAX_TOKENS, dim) embedding matrix from a GloVe .txt file, and the share of the
    vocabulary GloVe covers. Rows for padding and unknown words stay zero."""
    vocab = vectorizer.get_vocabulary()
    index = {word: i for i, word in enumerate(vocab)}
    matrix = np.zeros((MAX_TOKENS, dim), dtype="float32")
    hits = 0
    with open(glove_path, encoding="utf8") as f:
        for line in f:
            word, *values = line.rstrip().split(" ")
            i = index.get(word)
            if i is not None and i > 1:
                matrix[i] = np.asarray(values, dtype="float32")
                hits += 1
    return matrix, hits / max(len(vocab) - 2, 1)


def build_lstm(vectorizer, units=64, bidirectional=True, dropout=0.4, embedding_matrix=None):
    """String in, (10,) softmax out. Pass embedding_matrix to use frozen GloVe vectors."""
    keras.utils.set_random_seed(SEED)
    inputs = keras.Input(shape=(1,), dtype="string", name="text")
    x = vectorizer(inputs)
    if embedding_matrix is None:
        x = layers.Embedding(MAX_TOKENS, EMBED_DIM, mask_zero=True, name="embedding")(x)
    else:
        x = layers.Embedding(MAX_TOKENS, embedding_matrix.shape[1], mask_zero=True,
                             embeddings_initializer=keras.initializers.Constant(embedding_matrix),
                             trainable=False, name="embedding")(x)
    lstm = layers.LSTM(units, dropout=dropout, name="lstm")
    x = layers.Bidirectional(lstm, name="bilstm")(x) if bidirectional else lstm(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="probs")(x)
    model = keras.Model(inputs, outputs, name="nlp_bilstm" if bidirectional else "nlp_lstm")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def class_weights(labels):
    """Balanced class weights, so classes with fewer training sentences still count."""
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    return {i: len(labels) / (NUM_CLASSES * c) for i, c in enumerate(counts) if c > 0}


def train(model, train_data, val_data, epochs=60, patience=8, verbose=0):
    """Fit with early stopping on val_loss. train_data and val_data are (texts, labels)."""
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                         restore_best_weights=True)
    return model.fit(to_tensor(train_data[0]), train_data[1],
                     validation_data=(to_tensor(val_data[0]), val_data[1]),
                     epochs=epochs, batch_size=32, class_weight=class_weights(train_data[1]),
                     callbacks=[stop], verbose=verbose)


def predict_text(text: str) -> np.ndarray:
    """Input: free text. Output: (10,) float32 probabilities in CLASSES order.
    Empty or whitespace-only text returns 0.1 for every class and does not load the model."""
    global _model
    if not text or not text.strip():
        return np.full(NUM_CLASSES, 1.0 / NUM_CLASSES, dtype="float32")
    if _model is None:
        _model = keras.models.load_model(MODEL_PATH)
    return _model.predict(to_tensor([text]), verbose=0)[0].astype("float32")


if __name__ == "__main__":
    import sys
    text = " ".join(sys.argv[1:]) or "brown rings on lower leaves"
    p = predict_text(text)
    for i in np.argsort(p)[::-1][:3]:
        print(f"{p[i]:.3f}  {CLASSES[i]}")
