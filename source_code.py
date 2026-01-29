import tensorflow as tf
from tensorflow.python.keras import backend as K
from matplotlib import pyplot
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import tensorflow as tf
from bs4 import BeautifulSoup
from tensorflow.keras.layers import Bidirectional, LSTM, Input, Embedding, Dense, TimeDistributed, Concatenate, Attention
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from keras import backend as K 
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
import pandas as pd
import nltk
from nltk.stem import PorterStemmer
import re
import string
import pickle
import matplotlib.pyplot as plt
from keras.preprocessing.text import Tokenizer 
from tensorflow.keras.preprocessing.sequence import pad_sequences

#from keras.preprocessing.sequence import pad_sequences
logger = tf.get_logger()

class AttentionLayer(tf.keras.layers.Layer):
    """
    This class implements Bahdanau attention (https://arxiv.org/pdf/1409.0473.pdf).
    There are three sets of weights introduced W_a, U_a, and V_a
     """

    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        assert isinstance(input_shape, list)
        # Create a trainable weight variable for this layer.

        self.W_a = self.add_weight(name='W_a',
                                   shape=tf.TensorShape((input_shape[0][2], input_shape[0][2])),
                                   initializer='uniform',
                                   trainable=True)
        self.U_a = self.add_weight(name='U_a',
                                   shape=tf.TensorShape((input_shape[1][2], input_shape[0][2])),
                                   initializer='uniform',
                                   trainable=True)
        self.V_a = self.add_weight(name='V_a',
                                   shape=tf.TensorShape((input_shape[0][2], 1)),
                                   initializer='uniform',
                                   trainable=True)

        super(AttentionLayer, self).build(input_shape)  # Be sure to call this at the end

    def call(self, inputs):
        """
        inputs: [encoder_output_sequence, decoder_output_sequence]
        """
        assert type(inputs) == list
        encoder_out_seq, decoder_out_seq = inputs

        logger.debug(f"encoder_out_seq.shape = {encoder_out_seq.shape}")
        logger.debug(f"decoder_out_seq.shape = {decoder_out_seq.shape}")

        def energy_step(inputs, states):
            """ Step function for computing energy for a single decoder state
            inputs: (batchsize * 1 * de_in_dim)
            states: (batchsize * 1 * de_latent_dim)
            """

            logger.debug("Running energy computation step")

            if not isinstance(states, (list, tuple)):
                raise TypeError(f"States must be an iterable. Got {states} of type {type(states)}")

            encoder_full_seq = states[-1]

            """ Computing S.Wa where S=[s0, s1, ..., si]"""
            # <= batch size * en_seq_len * latent_dim
            W_a_dot_s = K.dot(encoder_full_seq, self.W_a)

            """ Computing hj.Ua """
            U_a_dot_h = K.expand_dims(K.dot(inputs, self.U_a), 1)  # <= batch_size, 1, latent_dim

            logger.debug(f"U_a_dot_h.shape = {U_a_dot_h.shape}")

            """ tanh(S.Wa + hj.Ua) """
            # <= batch_size*en_seq_len, latent_dim
            Ws_plus_Uh = K.tanh(W_a_dot_s + U_a_dot_h)

            logger.debug(f"Ws_plus_Uh.shape = {Ws_plus_Uh.shape}")

            """ softmax(va.tanh(S.Wa + hj.Ua)) """
            # <= batch_size, en_seq_len
            e_i = K.squeeze(K.dot(Ws_plus_Uh, self.V_a), axis=-1)
            # <= batch_size, en_seq_len
            e_i = K.softmax(e_i)

            logger.debug(f"ei.shape = {e_i.shape}")

            return e_i, [e_i]

        def context_step(inputs, states):
            """ Step function for computing ci using ei """

            logger.debug("Running attention vector computation step")

            if not isinstance(states, (list, tuple)):
                raise TypeError(f"States must be an iterable. Got {states} of type {type(states)}")

            encoder_full_seq = states[-1]

            # <= batch_size, hidden_size
            c_i = K.sum(encoder_full_seq * K.expand_dims(inputs, -1), axis=1)

            logger.debug(f"ci.shape = {c_i.shape}")

            return c_i, [c_i]

        # we don't maintain states between steps when computing attention
        # attention is stateless, so we're passing a fake state for RNN step function
        fake_state_c = K.sum(encoder_out_seq, axis=1)
        fake_state_e = K.sum(encoder_out_seq, axis=2)  # <= (batch_size, enc_seq_len, latent_dim

        """ Computing energy outputs """
        # e_outputs => (batch_size, de_seq_len, en_seq_len)
        last_out, e_outputs, _ = K.rnn(
            energy_step, decoder_out_seq, [fake_state_e], constants=[encoder_out_seq]
        )

        """ Computing context vectors """
        last_out, c_outputs, _ = K.rnn(
            context_step, e_outputs, [fake_state_c], constants=[encoder_out_seq]
        )

        return c_outputs, e_outputs

    def compute_output_shape(self, input_shape):
        """ Outputs produced by the layer """
        return [
            tf.TensorShape((input_shape[1][0], input_shape[1][1], input_shape[1][2])),
            tf.TensorShape((input_shape[1][0], input_shape[1][1], input_shape[0][1]))
        ]


data=pd.read_csv("data.csv",nrows=150000,usecols=[0,1])
#data.drop_duplicates(subset = ['Text'], inplace = True)
data.dropna(axis = 0, inplace = True)
data.head()
data.info()
# Initialize Porter Stemmer
stemmer = PorterStemmer()
# Load your CSV file
data = pd.read_csv("data.csv", sep=",",usecols=[0,1])
# Define contractions dictionary if it's defined somewhere else
contractions = {
    "ಡಾ.":"ಡಾಕ್ಟರ್" ,
    "ಡಾ":"ಡಾಕ್ಟರ್",
    "ಮೋ.":"ಮೋಹಮ್ಮದ್",
    "ಮು.":"ಮುಹಮ್ಮದ್",
    "ರೇಜಿ.": "ರಜಿಸ್ಟ್ರೇಷನ್" ,
    "ರೇಜೀ.":"ರಜಿಸ್ಟ್ರೇಷನ್",
}
# Define function for cleaning text and stemming
def cleaner(text, remove_stopwords=True, stem_text=True):
    # Function to stem words
    def kannada_stemmer(word):
        suffixes = ["ದ", "ಗಳ", "ವನ್ನು", "ದಲ್ಲಿ", "ದಿಂದ", "ಗಳಿಗೆ", "ಗಳಲ್ಲಿ", "ಗಳಿಂದ", "ದಾಗಿ", "ನಲ್ಲಿ"]
        for suffix in suffixes:
            if word.endswith(suffix):
                return word[:-len(suffix)]
        return word

    # Apply contractions if any
    if True:
        text = text.split()
        new_text = []
        for word in text:
            if word in contractions:
                new_text.append(contractions[word])
            else:
                new_text.append(word)
        text = " ".join(new_text)

    # Define regex patterns for cleaning
    whitespace = re.compile(u"[\s\u0020\u00a0\u1680\u180e\u202f\u205f\u3000\u2000-\u200a\u200c\u200b]+", re.UNICODE)
    punct = u"[(),$%^&*+={}\[\]:\"|\'\~`<>/,¦!?½£¶¼©⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞⅟↉¤¿º;-]+"
    kannada_fullstop = u"\u0C9A" # Kannada full stop
    punct_seq = u"['\"“”‘’]+|[.?!,…]+|[:;]+"

    # Apply regex patterns for cleaning
    text = re.sub(punct, " ", text)
    text = re.sub(punct_seq, " ", text)
    text = whitespace.sub(" ", text).strip()

    # Apply additional cleaning steps
    text = re.sub(r'https?:\/\/.[\r\n]', '', text, flags=re.MULTILINE)
    text = re.sub(r'[_"\-;%()|+&=*%.,!?:#$@\[\]/]। ,', ' ', text)
    text = re.sub(r'<br />', ' ', text)
    text = re.sub(r'\'', ' ', text)
    text = re.sub(r"[\@$#%~+-\.\'।\"]", " ", text)
    text = re.sub(r"(?m)^\s+", "", text)
    text = re.sub("[()‘’!/]","",text)
    text = re.sub("[‘’]","",text)
    text = re.sub("[:]","",text)
    text = re.sub('\ |\?|\.|\!|\/|\;|\:', ' ',text)
    text = text.strip("/")

    # Apply stemming
    if stem_text:
        text = ' '.join(kannada_stemmer(word) for word in text.split())

    # Remove stopwords
    if remove_stopwords:
        with open('stopwords.txt', 'r', encoding="utf-8") as f:
            stopwords = set(f.read().splitlines())
        text = ' '.join(word for word in text.split() if word.lower() not in stopwords)

    return text
# Clean and stem article titles
cleaned_summary = []
for summary in data.iloc[:,0]:
    if isinstance(summary, str):
        cleaned_summary.append(cleaner(summary, remove_stopwords=True, stem_text=True))
    else:
       cleaned_summary.append("")
# Clean and stem article content
cleaned_text = []
for text in data.iloc[:,0]:
    if isinstance(text, str):
        cleaned_text.append(cleaner(text, remove_stopwords=True, stem_text=True))
    else:
        cleaned_text.append("")
# Print cleaned and stemmed summaries and texts
for i in range(5):
    print("Clean Text:#", i+1)
    print("Clean Summary:", cleaned_summary[i])
    print("Clean Text:", cleaned_text[i])
    print()
data['cleaned_text']=cleaned_text
data['cleaned_summary']=cleaned_summary
data.replace('', np.nan, inplace=True)
data.dropna(axis=0,inplace=True)
text_word_count = []
summary_word_count = []
# populate the lists with sentence lengths
for i in data['cleaned_text']:
      text_word_count.append(len(i.split()))
for i in data['cleaned_summary']:
      summary_word_count.append(len(i.split()))

length_df = pd.DataFrame({'text':text_word_count, 'summary':summary_word_count})

length_df.hist(bins = 30)
plt.show()
cnt=0
for i in data['cleaned_summary']:
    if(len(i.split())<=8):
        cnt=cnt+1
print(cnt/len(data['cleaned_summary']))
max_text_len = max(len(text.split()) for text in data['cleaned_text'])
max_summary_len = max(len(summary.split()) for summary in data['cleaned_summary'])
print("Maximum text length:", max_text_len)
print("Maximum summary length:", max_summary_len)
cleaned_text =np.array(data['cleaned_text'])
cleaned_summary=np.array(data['cleaned_summary'])
short_text=[]
short_summary=[]
for i in range(len(cleaned_text)):
    if(len(cleaned_summary[i].split())<=max_summary_len and len(cleaned_text[i].split())<=max_text_len):
        short_text.append(cleaned_text[i])
        short_summary.append(cleaned_summary[i])
        df=pd.DataFrame({'text':short_text,'summary':short_summary})
df['summary'] = df['summary'].apply(lambda x : 'sostok '+ x + ' eostok')
x_tr,x_val,y_tr,y_val=train_test_split(np.array(df['text']),np.array(df['summary']),test_size=0.1,random_state=0,shuffle=True) 
#prepare a tokenizer for reviews on training data
x_tokenizer = Tokenizer() 
x_tokenizer.fit_on_texts(list(x_tr))
thresh=4
cnt=0
tot_cnt=0
freq=0
tot_freq=0
for key,value in x_tokenizer.word_counts.items():
    tot_cnt=tot_cnt+1
    tot_freq=tot_freq+value
    if(value<thresh):
        cnt=cnt+1
        freq=freq+value
print("% of rare words in vocabulary:",(cnt/tot_cnt)*100)
print("Total Coverage of rare words:",(freq/tot_freq)*100)
# Prepare a tokenizer for reviews on training data
x_tokenizer = Tokenizer(num_words=tot_cnt-cnt, lower=False)  # Set lower=False to preserve case
x_tokenizer.fit_on_texts(list(x_tr))
# Convert text sequences into integer sequences
x_tr_seq = x_tokenizer.texts_to_sequences(x_tr)
x_val_seq = x_tokenizer.texts_to_sequences(x_val)
# Padding zero up to maximum length
x_tr = pad_sequences(x_tr_seq, maxlen=max_text_len, padding='post')
x_val = pad_sequences(x_val_seq, maxlen=max_text_len, padding='post')
# Size of vocabulary (+1 for padding token)
x_voc = x_tokenizer.num_words + 1
x_voc
#prepare a tokenizer for reviews on training data
y_tokenizer = Tokenizer()   
y_tokenizer.fit_on_texts(list(y_tr))
thresh=6
cnt=0
tot_cnt=0
freq=0
tot_freq=0
for key,value in y_tokenizer.word_counts.items():
    tot_cnt=tot_cnt+1
    tot_freq=tot_freq+value
    if(value<thresh):
        cnt=cnt+1
        freq=freq+value
print("% of rare words in vocabulary:",(cnt/tot_cnt)*100)
print("Total Coverage of rare words:",(freq/tot_freq)*100)
# Prepare a tokenizer for summaries on training data
y_tokenizer = Tokenizer(num_words=tot_cnt-cnt, lower=False)  # Set lower=False to preserve case
y_tokenizer.fit_on_texts(list(y_tr))
# Convert text sequences into integer sequences for summaries
y_tr_seq = y_tokenizer.texts_to_sequences(y_tr)
y_val_seq = y_tokenizer.texts_to_sequences(y_val)
# Padding zero up to the maximum summary length
y_tr = pad_sequences(y_tr_seq, maxlen=max_summary_len, padding='post')
y_val = pad_sequences(y_val_seq, maxlen=max_summary_len, padding='post')
# Size of vocabulary for summaries (+1 for padding token)
y_voc = y_tokenizer.num_words + 1
y_tokenizer.word_counts['sostok'],len(y_tr)  
ind=[]
for i in range(len(y_tr)):
    cnt=0
    for j in y_tr[i]:
        if j!=0:
            cnt=cnt+1
    if(cnt==2):
        ind.append(i)
y_tr=np.delete(y_tr,ind, axis=0)
x_tr=np.delete(x_tr,ind, axis=0)
ind=[]
for i in range(len(y_val)):
    cnt=0
    for j in y_val[i]:
        if j!=0:
            cnt=cnt+1
    if(cnt==2):
        ind.append(i)
y_val=np.delete(y_val,ind, axis=0)
x_val=np.delete(x_val,ind, axis=0)
K.clear_session()
latent_dim = 400
embedding_dim=300
# Encoder
encoder_inputs = Input(shape=(max_text_len,))
#embedding layer
enc_emb =  Embedding(x_voc, embedding_dim,trainable=True)(encoder_inputs)
#encoder lstm 1
encoder_lstm1 = LSTM(latent_dim,return_sequences=True,return_state=True,dropout=0.4,recurrent_dropout=0.4)
encoder_output1, state_h1, state_c1 = encoder_lstm1(enc_emb)
#encoder lstm 2
encoder_lstm2 = LSTM(latent_dim,return_sequences=True,return_state=True,dropout=0.4,recurrent_dropout=0.4)
encoder_output2, state_h2, state_c2 = encoder_lstm2(encoder_output1)
#encoder lstm 3
encoder_lstm3=LSTM(latent_dim, return_state=True, return_sequences=True,dropout=0.4,recurrent_dropout=0.4)
encoder_outputs, state_h, state_c= encoder_lstm3(encoder_output2)
# Set up the decoder, using `encoder_states` as initial state.
decoder_inputs = Input(shape=(None,))
#embedding layer
dec_emb_layer = Embedding(y_voc, embedding_dim,trainable=True)
dec_emb = dec_emb_layer(decoder_inputs)
decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True,dropout=0.4,recurrent_dropout=0.2)
decoder_outputs,decoder_fwd_state, decoder_back_state = decoder_lstm(dec_emb,initial_state=[state_h, state_c])
# Attention layer
attn_layer = AttentionLayer(name='attention_layer')
attn_out, attn_states = attn_layer([encoder_outputs, decoder_outputs])
# Concat attention input and decoder LSTM output
decoder_concat_input = Concatenate(axis=-1, name='concat_layer')([decoder_outputs, attn_out])
#dense layer
decoder_dense =  TimeDistributed(Dense(y_voc, activation='softmax'))
decoder_outputs = decoder_dense(decoder_concat_input)
# Define the model 
model = Model([encoder_inputs, decoder_inputs], decoder_outputs)
model.summary() 
model.compile(optimizer='rmsprop', loss='sparse_categorical_crossentropy')
es = EarlyStopping(monitor='val_loss', mode='min', verbose=1,patience=2)
history=model.fit([x_tr,y_tr[:,:-1]], y_tr.reshape(y_tr.shape[0],y_tr.shape[1], 1)[:,1:] ,epochs=25,callbacks=[es],batch_size=32, validation_data=([x_val,y_val[:,:-1]], y_val.reshape(y_val.shape[0],y_val.shape[1], 1)[:,1:]))
pyplot.plot(history.history['loss'], label='train')
pyplot.plot(history.history['val_loss'], label='test')
pyplot.legend()
pyplot.show()
reverse_target_word_index=y_tokenizer.index_word
# print("this is a reverse",reverse_target_word_index)
reverse_source_word_index=x_tokenizer.index_word
target_word_index=y_tokenizer.word_index
# Encode the input sequence to get the feature vector
encoder_model = Model(inputs=encoder_inputs,outputs=[encoder_outputs, state_h, state_c])
# Decoder setup
# Below tensors will hold the states of the previous time step
decoder_state_input_h = Input(shape=(latent_dim,))
decoder_state_input_c = Input(shape=(latent_dim,))
decoder_hidden_state_input = Input(shape=(max_text_len,latent_dim))
# Get the embeddings of the decoder sequence
dec_emb2= dec_emb_layer(decoder_inputs) 
# To predict the next word in the sequence, set the initial states to the states from the previous time step
decoder_outputs2, state_h2, state_c2 = decoder_lstm(dec_emb2, initial_state=[decoder_state_input_h, decoder_state_input_c])
#attention inference
attn_out_inf, attn_states_inf = attn_layer([decoder_hidden_state_input, decoder_outputs2])
decoder_inf_concat = Concatenate(axis=-1, name='concat')([decoder_outputs2, attn_out_inf])
# A dense softmax layer to generate prob dist. over the target vocabulary
decoder_outputs2 = decoder_dense(decoder_inf_concat) 
# Final decoder model
decoder_model = Model(
    [decoder_inputs] + [decoder_hidden_state_input,decoder_state_input_h, decoder_state_input_c],
    [decoder_outputs2] + [state_h2, state_c2])
import numpy as np
def decode_sequence_beam_search(input_seq, beam_width=3, min_summary_length=10, max_summary_length=50):
    
    # Encode the input as state vectors.
    e_out, e_h, e_c = encoder_model.predict(input_seq)
    
    # Generate empty target sequence of length 1.
    start_token_index = target_word_index['sostok']
    
    # Initialize the beam with the start token
    beams = [(0, [start_token_index], e_h, e_c)]  # (score, sequence, h, c)
    
    stop_condition = False
    while not stop_condition and len(beams) > 0:
        all_candidates = []
        for score, seq, h, c in beams:
            target_seq = np.zeros((1, 1))
            target_seq[0, 0] = seq[-1]
            
            # Predict the next word
            output_tokens, h, c = decoder_model.predict([target_seq] + [e_out, h, c])
            
            # Get top `beam_width` candidate tokens and their probabilities
            top_indices = np.argsort(output_tokens[0, -1, :])[-beam_width:]
            for i in top_indices:
                candidate = (score + np.log(output_tokens[0, -1, i]), seq + [i], h, c)
                all_candidates.append(candidate)
        
        # Sort candidates by score and select the top `beam_width`
        ordered = sorted(all_candidates, key=lambda tup: tup[0], reverse=True)
        beams = ordered[:beam_width]
        
        # Check for stop condition
        stop_condition = any(seq[-1] == target_word_index['eostok'] for _, seq, _, _ in beams)
        stop_condition = stop_condition or all(len(seq) >= max_summary_length for _, seq, _, _ in beams)

    # Select the best sequence from the final beam that meets the length conditions
    best_seq = None
    best_score = -np.inf
    for score, seq, _, _ in beams:
        if seq[-1] == target_word_index['eostok'] and len(seq) >= min_summary_length:
            if score > best_score:
                best_seq = seq
                best_score = score

    if best_seq is None:  # If no suitable sequence is found, fall back to the best available
        best_seq = beams[0][1]

    # Convert the sequence of indices to words
    decoded_sentence = ' '.join(reverse_target_word_index[i] for i in best_seq if i not in {target_word_index['sostok'], target_word_index['eostok']})
    return decoded_sentence

# Test the function
for i in range(5):
    input_seq = x_val[i].reshape(1, max_text_len)
    decoded_sentence = decode_sequence_beam_search(input_seq)
    print("Original summary:", y_val[i])
    print("Generated summary:", decoded_sentence)
    print("\n")

def preprocess_text(text, max_len):
    text = text.lower()
    text = ' '.join(text.split()[:max_len])
    return text

"""# Tokenize and pad sequences
encoder_input_data = pad_sequences(encoder_inputs, maxlen=max_text_len, padding='post')
decoder_input_data = pad_sequences(decoder_inputs, maxlen=max_summary_len, padding='post')
"""
def seq2summary(input_seq):
    newString=''
    for i in input_seq:
        if((i!=0 and i!=target_word_index['sostok']) and i!=target_word_index['eostok']):
            newString=newString+reverse_target_word_index[i]+' '
    return newString

def seq2text(input_seq):
    newString=''
    for i in input_seq:
        if(i!=0):
            newString=newString+reverse_source_word_index[i]+' '
    return newString

# Apply post-processing to the generated summary
#generated_summary = post_process_summary(decode_sequence_beam_search)

max_summary_length = 100
generated_summaries = []
original_summaries = []

for i in range(10):
    generated_summary = decode_sequence_beam_search(x_tr[i].reshape(1, max_text_len), max_summary_length)
    if len(generated_summary) == 0:
        continue
    print("Review:", seq2text(x_tr[i]))
    original_summaries.append(seq2summary(y_tr[i]))
    generated_summaries.append(generated_summary)
    print("Original summary:", seq2summary(y_tr[i]))
    print("Generated summary:", generated_summary)
    print("\n")

from rouge import Rouge

# Function to calculate Rouge scores
def calculate_rouge_scores(original_summaries, generated_summaries):
    rouge = Rouge()
    scores = rouge.get_scores(generated_summaries, original_summaries, avg=True)
    return scores
rouge_scores = calculate_rouge_scores(original_summaries, generated_summaries)
print("Rouge Scores:", rouge_scores)
def calculate_average_rouge_f1(rouge_scores):
    # Extract F1 scores from the ROUGE scores dictionary
    rouge_1_f1 = rouge_scores['rouge-1']['f']
    rouge_2_f1 = rouge_scores['rouge-2']['f']
    rouge_l_f1 = rouge_scores['rouge-l']['f']
    
    # Calculatec the average F1 score
    average_f1 = (rouge_1_f1 + rouge_2_f1 + rouge_l_f1) / 3.0
    
    return average_f1
average_f1 = calculate_average_rouge_f1(rouge_scores)
print(f'Average ROUGE F1 Score: {average_f1:.4f}')
