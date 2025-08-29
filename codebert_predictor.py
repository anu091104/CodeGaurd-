from transformers import RobertaForSequenceClassification, RobertaTokenizer
import torch

model_path = "./codebert-syntax-model"  # folder created after saving

model = RobertaForSequenceClassification.from_pretrained(model_path)
tokenizer = RobertaTokenizer.from_pretrained(model_path)
model.eval()
