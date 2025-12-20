# Twitter Sentiment Analysis

This project implements an end-to-end Twitter Sentiment Classification system using
Machine Learning, Deep Learning, and Transformer-based models.

The final deployed model is **DistilBERT**, selected based on accuracy, stability,
and real-world performance.

---

## 🔍 Problem Statement
Classify tweets into:
- **0 → Negative**
- **1 → Positive**

Dataset used: **Sentiment140**

---

## 🧠 Models Implemented
- Logistic Regression (TF-IDF)
- LSTM
- GRU
- **DistilBERT (distilbert-base-uncased)** ✅ *Final model*

---

## 🚀 Final Model Performance (DistilBERT)
- Accuracy: **80%**
- Precision: **0.80**
- Recall: **0.80**
- F1-score: **0.80**

---

## 🖥️ How to Run the Flask App (WSL/Linux)

### 1. Activate virtual environment
```bash
source venv/bin/activate
