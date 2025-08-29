from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments
from dataset import get_dataset
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# 1. Load the dataset
train_dataset, test_dataset = get_dataset()

# 2. Load model
model_name = "microsoft/codebert-base"
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

# 3. Define metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}

# 4. Training arguments (without `evaluation_strategy`)
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=10,
    do_eval=True,  # Retained if your version still supports it
    save_total_limit=2,
    seed=42,
)

# 5. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics
)

# 6. Train
trainer.train()


# 7. Evaluate
results = trainer.evaluate()
print("Evaluation Results:", results)
