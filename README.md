# Kannada Abstractive Text Summarization using Seq2Seq Model

## 📘 Overview
Automatic text summarization is essential due to the rapid growth of digital content.  
While many summarization systems exist for English, very limited work has been done for Indian
regional languages.

This project focuses on **abstractive text summarization for Kannada language** using a
**Sequence-to-Sequence (Seq2Seq) model with Attention mechanism**, capable of generating
concise summaries by understanding context rather than extracting sentences.

---

## 🎯 Objectives
- Develop an abstractive summarization model for Kannada
- Generate meaningful summaries including numeric information
- Improve access to large Kannada text documents

---

## 🧠 Methodology
The system follows an **Encoder–Decoder architecture**:

- **Encoder**: LSTM network encodes the input Kannada text
- **Decoder**: LSTM network generates the summary
- **Attention Mechanism**: Helps the model focus on important parts of the input text

### Preprocessing Steps
- Text cleaning using regular expressions
- Tokenization
- Stop-word removal
- Stemming

---

## 🗂 Dataset
- ~10,000 Kannada news articles
- Sources: Dailyhunt, Vijayavani, Prajavani, Kannada Prabha, Sanjevani
- Format: CSV (headline + article)
- Split: 90% training, 10% testing

⚠️ Dataset is not uploaded due to size and licensing constraints.  
Only **sample data** is provided for demonstration.

---

## 🛠 Tech Stack
- Python
- TensorFlow / Keras
- NLTK
- NumPy, Pandas

---

## 📊 Results Summary
The model was evaluated using ROUGE metrics:

| Metric | F1 Score |
|------|----------|
| ROUGE-1 | 0.7046 |
| ROUGE-2 | 0.5499 |
| ROUGE-L | 0.7046 |
| **Average ROUGE F1** | **0.6531** |

Sample cleaned text and generated summaries are provided in the `docs` folders.

---

## 🚀 Future Enhancements
- Improved handling of Kannada ottakshara
- Multilingual numeric summarization