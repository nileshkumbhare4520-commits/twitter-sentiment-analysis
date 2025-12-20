# Twitter Sentiment Analysis – DistilBERT Deployment

This project implements an **end-to-end Twitter Sentiment Analysis system**
using classical machine learning, deep learning, and transformer-based models.
The final model is deployed as a **Flask web application with a simple HTML UI**
and is fully **Dockerized** for reproducible deployment.

---

## Problem Statement
Classify tweets into:
- **Negative (0)**
- **Positive (1)**

Dataset used: **Sentiment140**

---

## Dataset
- **Name:** Sentiment140  
- **Total Tweets:** ~1.6 Million  
- **Classes:** Negative, Positive (binary classification)  
- The dataset is noisy and contains URLs, mentions, hashtags, emojis, and informal language.

---

## Models Implemented

### 1. Logistic Regression (Baseline)
- TF-IDF feature extraction
- Fast training and strong baseline performance

**Performance**
- Accuracy: ~80%
- Precision / Recall / F1-score: ~0.80

---

### 2. Deep Learning Models (LSTM & GRU)
- Embedding layer + LSTM / GRU
- Trained on padded token sequences

**Performance**
- Accuracy: ~50%
- Models suffered from class bias and poor generalization

---

### 3. Transformer Model (Final Model)
- **Model:** `distilbert-base-uncased`
- Fine-tuned on Sentiment140 using GPU (Google Colab)

**Performance (Test Set)**
- Accuracy: **80%**
- Precision: **0.80**
- Recall: **0.80**
- F1-score: **0.80**

**DistilBERT was selected for deployment** due to stable and balanced performance.

---

## Web Application (Flask + HTML)

- A simple HTML-based UI is implemented using **Flask templates**
- Users can enter tweet text in the browser and get:
  - Sentiment (Positive / Negative)
  - Confidence score

---

## How to Run the Application (Local)

### 1 Activate virtual environment
```bash
source venv/bin/activate--->python3 app/app.py--->http://127.0.0.1:5000 (in Browser)





