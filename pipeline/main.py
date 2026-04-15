from src.preprocess import *
from src.train import *
from src.evaluate import *

def run_pipeline():
    print("Starting pipeline...")

    # Preprocessing
    df = preprocess_data("data/Telecom Customer Churn.csv")
    print("Preprocessing Completed")

    # Training
    model, X_test, y_test = train(df)
    print("Model Training Completed")

    # Evaluation
    accuracy = evaluate(model, X_test, y_test)
    print(f"Model Accuracy: {accuracy}")

    # Validation condition
    if accuracy < 0.75:
        raise Exception(f"Model accuracy below threshold: {accuracy}")
    
# model performance Accuracy >=7
    print("Pipeline executed successfully!")

if __name__ == "__main__":
    run_pipeline()