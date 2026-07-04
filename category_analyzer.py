# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# import os

# def analyze_by_category(results_path='outputs/reports/batch_results.csv', labels_path='data/SEP-28k_labels.csv'):
#     if not os.path.exists(results_path) or not os.path.exists(labels_path):
#         print("❌ Error: Results or Labels file missing.")
#         return

#     # 1. Load Data
#     results_df = pd.read_csv(results_path)
#     labels_df = pd.read_csv(labels_path)

#     # 2. Prepare for Merge
#     # Ensure filenames match (removing extensions if necessary)
#     # results_df['file_id'] = results_df['file'].str.replace('.wav', '', regex=False)
#     results_df['file_id'] = results_df['file'].str.replace('.wav', '', regex=False).str.replace('rem_', '', regex=False)

#     # 2. THE FIX: Force both columns to String (object) type
#     results_df['file_id'] = results_df['file_id'].astype(str)
#     labels_df['ClipId'] = labels_df['ClipId'].astype(str)

#     # Merge on the unique identifier (usually 'Show' + 'Episode' + 'ClipID' in SEP-28k)
#     # Note: Adjust 'LabelID' to match the actual ID column in your SEP-28k_labels.csv
#     # If your labels file has a direct 'file' column, use that.
#     merged_df = pd.merge(results_df, labels_df, left_on='file_id', right_on='ClipId')

#     # 3. Categorical Analysis
#     # SEP-28k categories usually include: Prolongation, Block, WordRep, SoundRep, Interjection
#     categories = ['Prolongation', 'Block', 'WordRep', 'SoundRep', 'Interjection']
#     cat_performance = []

#     for cat in categories:
#         if cat in merged_df.columns:
#             # Filter for rows where this specific disfluency is present (usually label >= 1)
#             subset = merged_df[merged_df[cat] >= 1]
#             if not subset.empty:
#                 avg_ed = subset['edit_dist'].mean()
#                 perfect_rate = (len(subset[subset['edit_dist'] == 0]) / len(subset)) * 100
#                 cat_performance.append({
#                     "Category": cat,
#                     "Avg Edit Distance": avg_ed,
#                     "Perfect Rate (%)": perfect_rate,
#                     "Sample Count": len(subset)
#                 })

#     perf_df = pd.DataFrame(cat_performance)
#     print("\n--- Categorical Performance Report ---")
#     print(perf_df.to_string(index=False))

#     # 4. Visualization
#     plt.figure(figsize=(12, 6))
#     sns.barplot(data=perf_df, x='Category', y='Avg Edit Distance', palette='viridis')
#     plt.title("Remediation Accuracy by Stutter Type (Lower is Better)")
#     plt.ylabel("Average Normalized Edit Distance")
#     plt.savefig("outputs/reports/categorical_performance.png")
#     plt.show()

# if __name__ == "__main__":
#     analyze_by_category()




# import pandas as pd
# import os
# import matplotlib.pyplot as plt
# import seaborn as sns

# def analyze_by_category(results_path='outputs/reports/batch_results.csv', labels_path='data/SEP-28k_labels.csv'):
#     # Load Data
#     if not os.path.exists(results_path) or not os.path.exists(labels_path):
#         print("❌ Error: Results or Labels file missing.")
#         return

#     results_df = pd.read_csv(results_path)
#     labels_df = pd.read_csv(labels_path)

#     # 1. Prepare for Merge: Clean filenames and Force to String
#     # results_df['file_id'] = results_df['file'].str.replace('.wav', '', regex=False).str.replace('rem_', '', regex=False)

#     results_df['file_id'] = results_df['file'].str.replace('.wav', '', regex=False).str.replace('rem_', '', regex=False)    
#     results_df['file_id'] = results_df['file_id'].astype(str)
#     labels_df['ClipId'] = labels_df['ClipId'].astype(str)

#     # 2. Merge
#     merged_df = pd.merge(results_df, labels_df, left_on='file_id', right_on='ClipId')

#     if merged_df.empty:
#         print("❌ Error: Merge resulted in 0 rows. Check if IDs match.")
#         return

#     print(f"✅ Successfully merged {len(merged_df)} records.")

#     # 3. Categorical Performance (Using your specific columns)
#     categories = ['Prolongation', 'Block', 'SoundRep', 'WordRep', 'Interjection', 'NoStutteredWords']
#     cat_performance = []

#     for cat in categories:
#         if cat in merged_df.columns:
#             # Clips where at least one listener flagged the disfluency
#             subset = merged_df[merged_df[cat] >= 1]
#             if not subset.empty:
#                 cat_performance.append({
#                     "Category": cat,
#                     "Avg Edit Distance": subset['edit_dist'].mean(),
#                     "Perfect Rate (%)": (len(subset[subset['edit_dist'] == 0]) / len(subset)) * 100,
#                     "Count": len(subset)
#                 })

#     perf_df = pd.DataFrame(cat_performance)
#     print("\n" + "="*45)
#     print("📊 REMEDIATION PERFORMANCE BY STUTTER TYPE")
#     print("="*45)
#     print(perf_df.to_string(index=False))

#     # 4. Generate Plot
#     plt.figure(figsize=(12, 6))
#     sns.barplot(data=perf_df, x='Category', y='Avg Edit Distance', palette='viridis')
#     plt.title("Speech Remediation Error by Category")
#     plt.ylabel("Avg Normalized Edit Distance (Lower is Better)")
#     plt.savefig("outputs/reports/categorical_performance.png")
#     plt.show()

# if __name__ == "__main__":
#     analyze_by_category()



import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns # Note: ensure seaborn is imported as sns

def analyze_by_category(results_path='outputs/reports/batch_results.csv', labels_path='data/SEP-28k_labels.csv'):
    # Load Data
    if not os.path.exists(results_path) or not os.path.exists(labels_path):
        print("❌ Error: Results or Labels file missing.")
        return

    results_df = pd.read_csv(results_path)
    labels_df = pd.read_csv(labels_path)

    # 1. Prepare for Merge: Clean filenames and Reconstruct Label IDs
    # results_df['file_id'] extracted from: 'FluencyBank_010_0.wav' -> 'FluencyBank_010_0'
    results_df['file_id'] = results_df['file'].str.replace('.wav', '', regex=False).str.replace('rem_', '', regex=False)
    results_df['file_id'] = results_df['file_id'].astype(str)

    # labels_df['full_id'] reconstructed from: Show='FluencyBank', EpId='010', ClipId='0'
    # This matches the 'FluencyBank_010_0' format in your results
    labels_df['full_id'] = (
        labels_df['Show'].astype(str) + "_" + 
        labels_df['EpId'].astype(str) + "_" + 
        labels_df['ClipId'].astype(str)
    )

    # 2. Merge on the reconstructed keys
    merged_df = pd.merge(results_df, labels_df, left_on='file_id', right_on='full_id')

    if merged_df.empty:
        print("❌ Error: Merge resulted in 0 rows. Check ID reconstruction logic.")
        print(f"Sample Result ID: {results_df['file_id'].iloc[0]}")
        print(f"Sample Label ID:  {labels_df['full_id'].iloc[0]}")
        return

    print(f"✅ Successfully merged {len(merged_df)} records.")

    # 3. Categorical Performance (Using your specific columns)
    categories = ['Prolongation', 'Block', 'SoundRep', 'WordRep', 'Interjection', 'NoStutteredWords']
    cat_performance = []

    import seaborn as sns # Standard import

    for cat in categories:
        if cat in merged_df.columns:
            # Clips where at least one listener flagged the disfluency
            subset = merged_df[merged_df[cat] >= 1]
            if not subset.empty:
                cat_performance.append({
                    "Category": cat,
                    "Avg Edit Distance": subset['edit_dist'].mean(),
                    "Perfect Rate (%)": (len(subset[subset['edit_dist'] == 0]) / len(subset)) * 100,
                    "Count": len(subset)
                })

    perf_df = pd.DataFrame(cat_performance)
    print("\n" + "="*45)
    print("📊 REMEDIATION PERFORMANCE BY STUTTER TYPE")
    print("="*45)
    print(perf_df.to_string(index=False))

    # 4. Generate Plot
    plt.figure(figsize=(12, 6))
    sns.barplot(data=perf_df, x='Category', y='Avg Edit Distance', palette='viridis', hue='Category', legend=False)
    plt.title("Speech Remediation Error by Category")
    plt.ylabel("Avg Normalized Edit Distance (Lower is Better)")
    plt.savefig("outputs/reports/categorical_performance.png")
    plt.show()

if __name__ == "__main__":
    analyze_by_category()