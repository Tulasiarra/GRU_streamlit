import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GRU, Dense

def run_gru_training():
    print("=" * 60)
    print("[SYSTEM] Initializing TensorFlow GRU Training Layer...")
    print("=" * 60)
    os.makedirs("models", exist_ok=True)
    
    # 1. Concise Vocabulary Mapping
    vocab = {"<PAD>": 0, "streamlined": 1, "fast": 2, "optimized": 3, 
             "bloated": 4, "heavy": 5, "redundant": 6}
    
    # 2. Classification sequences padded to 5 tokens
    X_train = np.array([
        [1, 2, 3, 0, 0],  # Positive
        [2, 3, 1, 0, 0],  # Positive
        [4, 5, 6, 0, 0],  # Negative
        [6, 4, 5, 0, 0]   # Negative
    ], dtype=np.int32)
    
    y_train = np.array([[1.0], [1.0], [0.0], [0.0]], dtype=np.float32)
    
    # 3. Keras GRU Architecture Layout
    model = Sequential([
        Embedding(input_dim=len(vocab), output_dim=16, mask_zero=True, input_length=5),
        # Single hidden track GRU layer optimization
        GRU(32, return_sequences=False),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    print("\n[INFO] Commencing model optimization loops...")
    model.fit(X_train, y_train, epochs=25, batch_size=2, verbose=1)
    
    # 4. Save Native Keras model format
    model.save("models/gru_model.h5")
    with open("models/gru_vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    print("\n✅ [SUCCESS] GRU weights successfully saved to models/gru_model.h5")

if __name__ == "__main__":
    run_gru_training()