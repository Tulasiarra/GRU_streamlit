import os
import pickle
import numpy as np
import tensorflow as tf
import re

def evaluate_gru_sentiment(user_string):
    model_path = "models/gru_model.h5"
    vocab_path = "models/gru_vocab.pkl"
    
    if not os.path.exists(model_path) or not os.path.exists(vocab_path):
        return None
        
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
        
    cleaned = re.sub(r"[^a-zA-Z\s]", "", user_string.lower()).strip()
    words = cleaned.split()
    
    indexed = [vocab.get(w, 0) for w in words]
    if len(indexed) < 5:
        indexed += [0] * (5 - len(indexed))
    else:
        indexed = indexed[:5]
        
    # Format vector into a numpy batch array shape (1, 5)
    tensor_input = np.array([indexed], dtype=np.int32)
    
    # Load native Keras model
    model = tf.keras.models.load_model(model_path)
    probability = float(model.predict(tensor_input, verbose=0)[0][0])
        
    return probability