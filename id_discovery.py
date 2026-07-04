import pandas as pd
results_df = pd.read_csv('outputs/reports/batch_results.csv')
labels_df = pd.read_csv('data/SEP-28k_labels.csv')

print("--- Results IDs (First 5) ---")
print(results_df['file'].head().tolist())

print("\n--- Labels IDs (First 5) ---")
print(labels_df['ClipId'].head().tolist())  