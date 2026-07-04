import pandas as pd
import os

def calculate_improvement():
    # Load your existing merged data logic
    results_path = 'outputs/reports/batch_results.csv'
    labels_path = 'data/SEP-28k_labels.csv'
    
    results_df = pd.read_csv(results_path)
    labels_df = pd.read_csv(labels_path)

    # Standard ID reconstruction for matching
    results_df['file_id'] = results_df['file'].str.replace('.wav', '', regex=False).str.replace('rem_', '', regex=False)
    labels_df['full_id'] = labels_df['Show'].astype(str) + "_" + labels_df['EpId'].astype(str) + "_" + labels_df['ClipId'].astype(str)
    
    merged_df = pd.merge(results_df, labels_df, left_on='file_id', right_on='full_id')

    # Categories where we expect the most "Text Shrinkage" (Removal of fillers)
    reduction_targets = ['WordRep', 'Interjection']
    
    print("\n" + "="*45)
    print("📈 FILLER REDUCTION ANALYSIS (PHASE-2)")
    print("="*45)

    for cat in reduction_targets:
        subset = merged_df[merged_df[cat] >= 1].copy()
        
        # Calculate length reduction (in characters)
        subset['orig_len'] = subset['original_text'].str.len()
        subset['rem_len'] = subset['remediated_text'].str.len()
        
        avg_reduction = ((subset['orig_len'] - subset['rem_len']) / subset['orig_len']).mean() * 100
        
        print(f"Category: {cat:15} | Avg Length Reduction: {avg_reduction:.2f}%")

if __name__ == "__main__":
    calculate_improvement()