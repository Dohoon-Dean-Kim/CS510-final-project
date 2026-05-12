import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset

def load_financebench():
    """
    Load FinanceBench directly from Hugging Face Datasets.
    """
    dataset = load_dataset("PatronusAI/financebench")
    
    # df -> dic
    train_data = dataset['train'].to_pandas().to_dict('records')
    return train_data

def inspect_data(data, num_samples=1):
    """
    Check the structure of the loaded data
    """
    for i in range(num_samples):
        sample = data[i]
        for key, value in sample.items():
            val_type = type(value).__name__
            val_str = str(value)[:100]
            print(f"- {key} ({val_type}): {val_str}")
        print("-" * 40)

if __name__ == "__main__":
    financebench_data = load_financebench()
    inspect_data(financebench_data, num_samples=1)