# import pandas as pd
# import os
# import shutil

# def generate_demo():
#     csv_path = 'outputs/reports/batch_results.csv'
#     output_dir = 'outputs/demo_reel'
#     remediated_dir = 'outputs/batch_remediated'
    
#     if not os.path.exists(csv_path):
#         print("❌ Error: Batch results not found.")
#         return

#     df = pd.read_csv(csv_path)

#     # 1. Filter for 'Perfect' remediations (Edit Distance = 0)
#     # 2. Sort by word count to find the longest, most impressive sentences
#     df['word_count'] = df['remediated_text'].str.split().str.len()
#     best_samples = df[df['edit_dist'] == 0].sort_values(by='word_count', ascending=False).head(10)

#     os.makedirs(output_dir, exist_ok=True)
    
#     print(f"--- Creating Demo Reel in {output_dir} ---")
#     demo_list = []

#     for i, row in best_samples.iterrows():
#         orig_name = row['file']
#         rem_name = f"rem_{orig_name}"
        
#         src_path = os.path.join(remediated_dir, rem_name)
#         dst_path = os.path.join(output_dir, rem_name)

#         if os.path.exists(src_path):
#             shutil.copy(src_path, dst_path)
#             demo_list.append({
#                 "Filename": orig_name,
#                 "Final Transcript": row['remediated_text']
#             })
#             print(f"✅ Exported: {orig_name}")

#     # Save a summary for your presentation slides
#     pd.DataFrame(demo_list).to_csv(os.path.join(output_dir, "demo_transcripts.csv"), index=False)
#     print("\n🚀 Demo Reel Complete! Check 'outputs/demo_reel' for audio and transcripts.")

# if __name__ == "__main__":
#     generate_demo()