from transformers import RobertaTokenizer, RobertaForSequenceClassification

# Load CodeBERT (it's a RoBERTa model pre-trained on code)
tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")
model = RobertaForSequenceClassification.from_pretrained("microsoft/codebert-base", num_labels=2)

print("Model and Tokenizer loaded successfully!")