import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load the trained model and tokenizer
model = load_model('next_word_lstm.h5')

with open('tokenizer.pickle', 'rb') as handle:
    tokenizer = pickle.load(handle)

def predict_next_word(model, tokenizer, text, max_sequence_len):
    # Convert the input text to a sequence of integers
    sequence = tokenizer.texts_to_sequences([text])[0]
    
    if len(sequence) >= max_sequence_len:
        sequence = sequence[-(max_sequence_len-1):]  # Keep only the last max_sequence_len-1 tokens

    # Pad the sequence to the maximum length
    padded_sequence = pad_sequences([sequence], maxlen=max_sequence_len-1, padding='pre')
    
    # Predict the next word
    predicted_probabilities = model.predict(padded_sequence)[0]
    predicted_index = np.argmax(predicted_probabilities)
    
    # Get the word corresponding to the predicted index
    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            return word
    return None

# Streamlit app
st.title("Next Word Prediction with LSTM")
input_text = st.text_input("Enter a sequence of words:")
if st.button("Predict Next Word"):
    if input_text:
        max_sequence_len = model.input_shape[1]  # Get the maximum sequence length from the model
        predicted_word = predict_next_word(model, tokenizer, input_text, max_sequence_len)
        if predicted_word:
            st.write(f"Predicted next word: {predicted_word}")
        else:
            st.write("Could not predict the next word.")
    else:
        st.write("Please enter a sequence of words.")