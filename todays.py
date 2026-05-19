import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, LSTM, Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Dummy data
# -----------------------------
num_samples = 100
max_len = 10
vocab = 11
embed_dim = 50

X = np.random.randint(1, vocab, size=(num_samples, max_len))
y = np.random.randint(0, 2, size=(num_samples,))
X = pad_sequences(X, maxlen=max_len, padding='post')

# =============================
# CNN MODEL
# =============================
cnn = Sequential([
    Embedding(input_dim=vocab, output_dim=embed_dim, input_shape=(max_len,)),
    Conv1D(64, 3, activation='relu'),
    GlobalMaxPooling1D(),
    Dense(1, activation='sigmoid')
])

cnn.compile(optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy'])

print("\n===== CNN MODEL SUMMARY =====")
cnn.summary()   # Ab values show hongi

cnn.fit(X, y, epochs=1, batch_size=16, verbose=1)

cnn_loss, cnn_acc = cnn.evaluate(X, y, verbose=0)
print("CNN Accuracy:", cnn_acc)

# =============================
# LSTM MODEL
# =============================
lstm = Sequential([
    Embedding(input_dim=vocab, output_dim=embed_dim, input_shape=(max_len,)),
    LSTM(50),
    Dense(1, activation='sigmoid')
])

lstm.compile(optimizer='adam',
             loss='binary_crossentropy',
             metrics=['accuracy'])

print("\n===== LSTM MODEL SUMMARY =====")
lstm.summary()   # Ab values show hongi

lstm.fit(X, y, epochs=1, batch_size=16, verbose=1)

lstm_loss, lstm_acc = lstm.evaluate(X, y, verbose=0)
print("LSTM Accuracy:", lstm_acc)