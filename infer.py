from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model_path = r"E:\lora_merge\checkpoints\sst2\model"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()

labels = {0: "Negative", 1: "Positive"}

print("=== SST-2 Sentiment Classifier (LoRA fine-tuned RoBERTa) ===")
print("Type a sentence and press Enter. Type 'quit' to exit.\n")

while True:
    text = input("Input: ")
    if text.lower() == "quit":
        break
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        output = model(**inputs)
    pred = output.logits.argmax(-1).item()
    print(f"Prediction: {labels[pred]}\n")