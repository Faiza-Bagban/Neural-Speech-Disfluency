import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os

# def generate_db_confusion_matrices():
#     print("🧠 Generating Confusion Matrices for each Noise Level...")
    
#     # Path setup
#     results_path = 'outputs/reports/batch_results.csv'
#     labels_path = 'data/SEP-28k_labels.csv'
#     output_folder = 'outputs/reports/confusion_matrices/'
    
#     if not os.path.exists(output_folder): os.makedirs(output_folder)

#     # 1. Load and Sync Data
#     res_df = pd.read_csv(results_path)
#     lab_df = pd.read_csv(labels_path)
    
#     res_df['file_id'] = res_df['file'].str.replace('.wav', '', regex=False).str.replace('rem_', '', regex=False)
#     lab_df['full_id'] = lab_df['Show'].astype(str) + "_" + lab_df['EpId'].astype(str) + "_" + lab_df['ClipId'].astype(str)
    
#     merged = pd.merge(res_df, lab_df, left_on='file_id', right_on='full_id')
    
#     # Standardize dB Bins using Seed 42
#     merged = merged.sample(frac=1, random_state=42).reset_index(drop=True)
#     merged['dB_Level'] = pd.qcut(merged.index, q=5, labels=[5, 10, 15, 20, 25])

#     db_levels = [5, 10, 15, 20, 25]

#     for db in db_levels:
#         subset = merged[merged['dB_Level'] == db]
        
#         # Ground Truth: 1 if the dataset says it's stuttered, 0 otherwise
#         y_true = (subset['NoStutteredWords'] > 0).astype(int)
        
#         # Prediction: 1 if our model actually changed the file (remediated)
#         y_pred = (subset['edit_dist'] > 0).astype(int)
        
#         # Compute Matrix
#         cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        
#         # --- Plotting ---
#         plt.figure(figsize=(8, 6))
#         sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
#                     xticklabels=['Predicted Fluent', 'Predicted Stutter'],
#                     yticklabels=['Actual Fluent', 'Actual Stutter'])
        
#         plt.title(f"Confusion Matrix @ {db} dB Noise\n(Model Detection vs. Ground Truth)", 
#                   fontsize=14, fontweight='bold', pad=20)
#         plt.xlabel("Model Action", fontsize=12)
#         plt.ylabel("Dataset Reality", fontsize=12)
        
#         # Save each dB level separately
#         output_path = os.path.join(output_folder, f"confusion_matrix_{db}dB.png")
#         plt.savefig(output_path, bbox_inches='tight', dpi=300)
#         plt.close()
#         print(f"✅ Saved matrix for {db}dB: {output_path}")



# 1 figure - all Confusion Matrices

def generate_db_confusion_matrices():
    print("🧠 Generating Joint Confusion Matrix Figure (5 Subplots)...")
    
    # Path setup
    results_path = 'outputs/reports/batch_results.csv'
    labels_path = 'data/SEP-28k_labels.csv'
    output_folder = 'outputs/reports/confusion_matrices/'
    
    if not os.path.exists(output_folder): os.makedirs(output_folder)

    # 1. Load and Sync Data
    res_df = pd.read_csv(results_path)
    lab_df = pd.read_csv(labels_path)
    
    res_df['file_id'] = res_df['file'].str.replace('.wav', '', regex=False).str.replace('rem_', '', regex=False)
    lab_df['full_id'] = lab_df['Show'].astype(str) + "_" + lab_df['EpId'].astype(str) + "_" + lab_df['ClipId'].astype(str)
    
    merged = pd.merge(res_df, lab_df, left_on='file_id', right_on='full_id')
    merged = merged.sample(frac=1, random_state=42).reset_index(drop=True)
    merged['dB_Level'] = pd.qcut(merged.index, q=5, labels=[5, 10, 15, 20, 25])

    db_levels = [5, 10, 15, 20, 25]

    # --- NEW: Initialize a single figure with 5 subplots ---
    fig, axes = plt.subplots(1, 5, figsize=(35, 7))

    for i, db in enumerate(db_levels):
        subset = merged[merged['dB_Level'] == db]
        y_true = (subset['NoStutteredWords'] > 0).astype(int)
        y_pred = (subset['edit_dist'] > 0).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        
        # --- Plotting on the specific axis (axes[i]) ---
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Pred Fluent', 'Pred Stutter'],
                    yticklabels=['Actual Fluent', 'Actual Stutter'],
                    ax=axes[i], cbar=False) # cbar=False for a cleaner look in subplots
        
        axes[i].set_title(f"{db} dB Noise", fontsize=16, fontweight='bold', pad=15)
        axes[i].set_xlabel("Model Action", fontsize=12)
        axes[i].set_ylabel("Dataset Reality", fontsize=12)

    # Global Title and Formatting
    plt.suptitle("Comparative Confusion Matrices across Variable Noise Floors (5dB - 25dB)", 
                 fontsize=22, y=1.1, fontweight='bold', color='#2c3e50')
    
    plt.tight_layout()
    
    # Save the single joint figure
    output_path = os.path.join(output_folder, "joint_confusion_matrices.png")
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.show()
    print(f"✅ Successfully saved joint matrix figure: {output_path}")

if __name__ == "__main__":
    generate_db_confusion_matrices()