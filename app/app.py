from flask import Flask, request, jsonify, render_template
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

app = Flask(__name__)   # creating Flask app

tokenizer = AutoTokenizer.from_pretrained("models/bert_model")   # load tokenizer
model = AutoModelForSequenceClassification.from_pretrained("models/bert_model")   # load trained BERT model

@app.route("/")
def home():
    return render_template("index.html")   # render main UI page

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()   # get JSON request
    text = data["text"]         # extract input text

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)   # tokenize text
    outputs = model(**inputs)   # run model inference

    probs = torch.softmax(outputs.logits, dim=1)   # convert logits to probabilities
    confidence, pred = torch.max(probs, dim=1)     # get prediction & confidence

    sentiment = "positive" if pred.item() == 1 else "negative"   # map class to label

    return jsonify({
        "text": text,
        "sentiment": sentiment,
        "confidence": round(confidence.item(), 2)
    })   # return JSON response

@app.route("/predict-ui", methods=["POST"])
def predict_ui():
    text = request.form["text"]   # get text from HTML form

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)   # tokenize input
    outputs = model(**inputs)     # model inference

    probs = torch.softmax(outputs.logits, dim=1)   # probabilities
    confidence, pred = torch.max(probs, dim=1)     # prediction

    sentiment = "positive" if pred.item() == 1 else "negative"   # sentiment label

    return render_template(
        "index.html",
        sentiment=sentiment,
        confidence=round(confidence.item(), 2)
    )   # show result on UI

if __name__ == "__main__":
    app.run(debug=True)   # run Flask app

