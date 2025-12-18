from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer = AutoTokenizer.from_pretrained("models/bert_model")
model = AutoModelForSequenceClassification.from_pretrained("models/bert_model")

print("BERT model loaded successfully")
