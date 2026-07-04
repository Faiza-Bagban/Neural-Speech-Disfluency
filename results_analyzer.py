# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# import os

# def analyze_batch_results(csv_path="outputs/reports/batch_results.csv"):
#     if not os.path.exists(csv_path):
#         print(f"❌ Error: {csv_path} not found. Wait for the batch to finish or process at least a few files.")
#         return

#     # 1. Load Data
#     df = pd.read_csv(csv_path)
#     total_files = len(df)
    
#     # 2. Calculate Key Metrics
#     avg_edit_dist = df['edit_dist'].mean()
#     median_edit_dist = df['edit_dist'].median()
#     perfect_remediations = len(df[df['edit_dist'] == 0])
#     success_rate = (perfect_remediations / total_files) * 100

#     print("\n" + "="*40)
#     print("📈 SPEECH REMEDIATION BATCH SUMMARY")
#     print("="*40)
#     print(f"Total Files Processed:     {total_files}")
#     print(f"Average Edit Distance:     {avg_edit_dist:.4f}")
#     print(f"Median Edit Distance:      {median_edit_dist:.4f}")
#     print(f"Perfect Matches (ED=0):    {perfect_remediations} ({success_rate:.1f}%)")
#     print("="*40)

#     # 3. Identify Top Failures (Candidates for further threshold tuning)
#     print("\n⚠️ TOP 5 MOST MODIFIED FILES (High Edit Distance):")
#     top_failures = df.sort_values(by='edit_dist', ascending=False).head(5)
#     for _, row in top_failures.iterrows():
#         print(f"- {row['file']} (ED: {row['edit_dist']:.2f})")

#     # 4. Visualization: Edit Distance Distribution
#     plt.figure(figsize=(10, 6))
#     sns.histplot(df['edit_dist'], bins=30, kde=True, color='teal')
#     plt.axvline(avg_edit_dist, color='red', linestyle='--', label=f'Avg ED: {avg_edit_dist:.2f}')
#     plt.title("Distribution of Normalized Edit Distance (Whisper)")
#     plt.xlabel("Edit Distance (Lower is Better)")
#     plt.ylabel("Frequency")
#     plt.legend()
    
#     # Save the plot
#     plt.savefig("outputs/reports/remediation_performance.png")
#     print("\n✅ Performance plot saved to outputs/reports/remediation_performance.png")
#     plt.show()

# if __name__ == "__main__":
#     analyze_batch_results()




import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_results():
    df = pd.read_csv("outputs/reports/batch_results.csv")
    
    # 1. Success Metrics
    avg_ed = df['edit_dist'].mean()
    perfect_matches = len(df[df['edit_dist'] == 0])
    total = len(df)
    
    print(f"Total Files: {total}")
    print(f"Average Edit Distance: {avg_ed:.4f}")
    print(f"Perfect Remediations (ED=0): {perfect_matches} ({perfect_matches/total:.1%})")

    # 2. Visualize
    plt.figure(figsize=(10, 6))
    sns.histplot(df['edit_dist'], bins=50, kde=True, color='teal')
    plt.title("Distribution of Normalized Edit Distance")
    plt.xlabel("Edit Distance (0.0 is perfect)")
    plt.savefig("outputs/reports/final_stats_plot.png")
    plt.show()

if __name__ == "__main__":
    analyze_results()