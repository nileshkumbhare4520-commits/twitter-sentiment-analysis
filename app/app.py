from flask import Flask, request, jsonify, render_template
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

app = Flask(__name__)

tokenizer = AutoTokenizer.from_pretrained("models/bert_model")
model = AutoModelForSequenceClassification.from_pretrained("models/bert_model")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data["text"]

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)
    confidence, pred = torch.max(probs, dim=1)

    sentiment = "positive" if pred.item() == 1 else "negative"

    return jsonify({
        "text": text,
        "sentiment": sentiment,
        "confidence": round(confidence.item(), 2)
    })

@app.route("/predict-ui", methods=["POST"])
def predict_ui():
    text = request.form["text"]

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)
    confidence, pred = torch.max(probs, dim=1)

    sentiment = "positive" if pred.item() == 1 else "negative"

    return render_template(
        "index.html",
        sentiment=sentiment,
        confidence=round(confidence.item(), 2)
    )

if __name__ == "__main__":
    app.run(debug=True)


