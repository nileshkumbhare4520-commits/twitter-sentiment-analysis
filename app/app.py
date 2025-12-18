from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# 1️⃣ Create Flask app FIRST
app = Flask(__name__)

# 2️⃣ Load model ONCE at startup
MODEL_PATH = "models/bert_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

# 3️⃣ Health check
@app.route("/", methods=["GET"])
def health():
    return {"status": "API running"}, 200

# 4️⃣ Prediction endpoint
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field"}), 400

    text = data["text"]

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()

    sentiment = "positive" if pred == 1 else "negative"

    return jsonify({
        "text": text,
        "sentiment": sentiment,
        "confidence": float(probs[0][pred])
    })

# 5️⃣ ENTRY POINT (VERY IMPORTANT)
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

# nilesh@Lenovo:~$ curl http://localhost:5000/
# {
#   "status": "API running"
# }
# nilesh@Lenovo:~$ curl -X POST http://localhost:5000/predict \
# -H "Content-Type: application/json" \
# -d '{"text":"I love this project, it is amazing!"}'
# {
#   "confidence": 0.9875659346580505,
#   "sentiment": "positive",
#   "text": "I love this project, it is amazing!"
# }
# nilesh@Lenovo:~$
