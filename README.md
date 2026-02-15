Next Word Prediction with LSTM

Overview

This project implements a Next Word Prediction model using Long Short-Term Memory (LSTM) neural networks. The model is trained on Shakespeare's Hamlet text and can predict the next word in a given sequence of words. A Streamlit web application is provided for easy interaction with the model.

Features

- LSTM-based Prediction: Utilizes a deep learning model with LSTM layers for accurate next word prediction.
- Web Interface: Interactive Streamlit app for real-time predictions.
- Pre-trained Model: Includes a trained model and tokenizer for immediate use.
- Text Preprocessing: Handles tokenization, sequence padding, and categorical encoding.

Installation

1. Clone the Repository:
   git clone <repository-url>
   cd lstm-next-word-prediction

2. Install Dependencies:
   Ensure you have Python 3.7+ installed. Install the required packages using pip:
   pip install -r requirements.txt

3. Download NLTK Data (if running the notebook):
   import nltk
   nltk.download('gutenberg')

Usage

Running the Streamlit App

1. Ensure the model file (next_word_lstm.h5) and tokenizer (tokenizer.pickle) are in the project directory.
2. Run the Streamlit app:
   streamlit run app.py
3. Open your browser to the provided URL (usually http://localhost:8501).
4. Enter a sequence of words in the text input and click "Predict Next Word" to see the prediction.

Training the Model (Optional)

If you want to retrain the model or experiment:

1. Open model.ipynb in Jupyter Notebook or JupyterLab.
2. Run the cells sequentially to:
   - Download and preprocess the Hamlet text.
   - Build and train the LSTM model.
   - Save the trained model and tokenizer.

Model Details

- Architecture:
  - Embedding layer (100 dimensions)
  - LSTM layer (150 units, return sequences=True)
  - Dropout (0.2)
  - LSTM layer (100 units)
  - Dense layer (softmax activation)

- Training:
  - Dataset: Shakespeare's Hamlet (from NLTK Gutenberg corpus)
  - Epochs: 50
  - Optimizer: Adam
  - Loss: Categorical Crossentropy
  - Validation Split: 20%

- Input Processing:
  - Text is tokenized and converted to sequences.
  - Sequences are padded to the maximum length.
  - Predictions are made on the last word in the sequence.

Dataset

The model is trained on the text of Hamlet by William Shakespeare, obtained from the NLTK Gutenberg corpus. The text is preprocessed by converting to lowercase and tokenizing into words.

Dependencies

- TensorFlow
- Pandas
- NumPy
- Scikit-learn
- TensorBoard
- Matplotlib
- Streamlit
- Scikeras
- NLTK
- IPyKernel

See requirements.txt for exact versions.

File Structure

- app.py: Streamlit web application
- model.ipynb: Jupyter notebook for model training
- next_word_lstm.h5: Trained LSTM model
- tokenizer.pickle: Saved tokenizer
- hamlet.txt: Raw Hamlet text
- requirements.txt: Python dependencies
- README.md: This file
