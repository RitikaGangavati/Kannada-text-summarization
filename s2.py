import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense, Concatenate, Attention
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
import pandas as pd

# Load your Kannada text and summary dataset
data = pd.read_csv('data.csv')
# Ensure your dataset has columns for Kannada text and corresponding summaries

# Preprocess the data
def preprocess_data(texts, summaries, max_text_len, max_summary_len):
    # Tokenize Kannada text
    text_tokenizer = Tokenizer()
    text_tokenizer.fit_on_texts(texts)
    text_seq = text_tokenizer.texts_to_sequences(texts)
    text_seq = pad_sequences(text_seq, maxlen=max_text_len, padding='post')
    
    # Tokenize summaries
    summary_tokenizer = Tokenizer()
    summary_tokenizer.fit_on_texts(summaries)
    summary_seq = summary_tokenizer.texts_to_sequences(summaries)
    summary_seq = pad_sequences(summary_seq, maxlen=max_summary_len, padding='post')
    
    return text_seq, summary_seq, text_tokenizer, summary_tokenizer

# Define the model
def define_model(latent_dim, max_text_len, max_summary_len, text_vocab_size, summary_vocab_size):
    # Encoder
    encoder_inputs = Input(shape=(max_text_len,))
    enc_emb = Embedding(text_vocab_size, latent_dim, trainable=True)(encoder_inputs)
    encoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True, dropout=0.4, recurrent_dropout=0.4)
    encoder_outputs, state_h, state_c = encoder_lstm(enc_emb)
    
    # Decoder
    decoder_inputs = Input(shape=(None,))
    dec_emb_layer = Embedding(summary_vocab_size, latent_dim, trainable=True)
    dec_emb = dec_emb_layer(decoder_inputs)
    decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True, dropout=0.4, recurrent_dropout=0.2)
    decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=[state_h, state_c])
    
    # Attention mechanism
    attn_layer = Attention()
    attn_out = attn_layer([encoder_outputs, decoder_outputs])
    decoder_concat_input = Concatenate(axis=-1)([decoder_outputs, attn_out])
    
    # Dense layer
    decoder_dense = Dense(summary_vocab_size, activation='softmax')
    decoder_outputs = decoder_dense(decoder_concat_input)
    
    # Define the model
    model = Model([encoder_inputs, decoder_inputs], decoder_outputs)
    return model

# Load and preprocess your dataset
# Example:
# texts = data['text'].tolist()
# summaries = data['summary'].tolist()
# max_text_len = max(len(text.split()) for text in texts)
# max_summary_len = max(len(summary.split()) for summary in summaries)
# text_seq, summary_seq, text_tokenizer, summary_tokenizer = preprocess_data(texts, summaries, max_text_len, max_summary_len)

# Split the dataset into training and validation sets
# text_train, text_val, summary_train, summary_val = train_test_split(text_seq, summary_seq, test_size=0.1, random_state=42)

# Define model parameters
latent_dim = 300
text_vocab_size = len(text_tokenizer.word_index) + 1
summary_vocab_size = len(summary_tokenizer.word_index) + 1
max_text_len = text_train.shape[1]
max_summary_len = summary_train.shape[1]

# Define and compile the model
model = define_model(latent_dim, max_text_len, max_summary_len, text_vocab_size, summary_vocab_size)
model.compile(optimizer='rmsprop', loss='sparse_categorical_crossentropy')

# Train the model
es = EarlyStopping(monitor='val_loss', mode='min', verbose=1, patience=2)
history = model.fit([text_train, summary_train[:,:-1]], summary_train.reshape(summary_train.shape[0],summary_train.shape[1], 1)[:,1:],
                    epochs=50, callbacks=[es], batch_size=64, validation_data=([text_val, summary_val[:,:-1]], summary_val.reshape(summary_val.shape[0],summary_val.shape[1], 1)[:,1:]))

# Evaluate the model
# Evaluate your model as per your requirements, e.g., by computing BLEU score, ROUGE score, etc.
