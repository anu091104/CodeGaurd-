import csv
from datasets import Dataset
from transformers import AutoTokenizer

def get_dataset(csv_path="cleaned_code_dataset.csv", model_name="microsoft/codebert-base", test_size=0.2):
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Read the cleaned CSV file
    codes = []
    labels = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            codes.append(row["code"])
            labels.append(int(row["label"]))

    # Create Hugging Face dataset
    data = {
        'code': codes,
        'label': labels
    }
    dataset = Dataset.from_dict(data)

    # Tokenization function
    def tokenize_function(example):
        return tokenizer(example["code"], padding="max_length", truncation=True)

    # Tokenize the dataset
    tokenized_dataset = dataset.map(tokenize_function)

    # Split into train and test sets
    split_dataset = tokenized_dataset.train_test_split(test_size=test_size)
    return split_dataset["train"], split_dataset["test"]

# ✅ Corrected entry point check
if __name__ == "__main__":
    train_ds, test_ds = get_dataset()
    print(f"Train size: {len(train_ds)}, Test size: {len(test_ds)}")
    print(train_ds[0])
