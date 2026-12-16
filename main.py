from src.evaluate import evaluate
from src.predict import MODEL_NAMES
from src.train import train_all

train_dir = "data/train"
test_dir = "data/test"
model_dir = "artifacts/models"
report_dir = "artifacts/reports"

# train_all(train_dir, model_dir)

for model_name in MODEL_NAMES:
    evaluate(test_dir, model_name, model_dir, report_dir)
