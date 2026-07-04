# import pandas as pd

# def get_test_samples():
#     results_path = 'outputs/reports/batch_results.csv'
#     res_df = pd.read_csv(results_path).sort_values(by='file').reset_index(drop=True)
    
#     # Mirroring the logic: 5 bins, 5 samples each
#     res_df['dB_Level'] = pd.qcut(res_df.index, q=5, labels=[5, 10, 15, 20, 25])
    
#     samples = []
#     for db in [5, 10, 15, 20, 25]:
#         # Pick 5 files from each category where the model actually made a change
#         subset = res_df[(res_df['dB_Level'] == db) & (res_df['edit_dist'] > 0)].head(5)
#         samples.append(subset[['file', 'dB_Level']])
    
#     final_list = pd.concat(samples)
#     print("📋 YOUR 25 SUBJECTIVE TEST FILES:")
#     print(final_list)
#     return final_list

# # Run this to see your list
# get_test_samples()


# import pandas as pd
# import numpy as np

# def get_test_samples():
#     results_path = 'outputs/reports/batch_results.csv'
#     res_df = pd.read_csv(results_path)
    
#     # CRITICAL: Same shuffle and seed as the graphs/tables
#     res_df = res_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
#     # Same 5 bins
#     res_df['dB_Level'] = pd.qcut(res_df.index, q=5, labels=[5, 10, 15, 20, 25])
    
#     samples = []
#     for db in [5, 10, 15, 20, 25]:
#         # Grab the first 5 remediated files in this specific shuffled bin
#         subset = res_df[(res_df['dB_Level'] == db) & (res_df['edit_dist'] > 0)].head(5)
#         samples.append(subset[['file', 'dB_Level']])
    
#     final_list = pd.concat(samples)
#     print("📋 NEW SYNCED TEST FILES (Use these for your Pie Charts):")
#     print(final_list)
    
#     # Save this list so you don't lose it
#     final_list.to_csv("outputs/reports/synced_test_list.csv", index=False)
#     return final_list

# if __name__ == "__main__":
#     get_test_samples()




import pandas as pd
import numpy as np

def get_test_samples():
    results_path = 'outputs/reports/batch_results.csv'
    res_df = pd.read_csv(results_path)
    
    # Use seed 42 to stay synced with your previous research data
    res_df = res_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Create 5 bins
    res_df['dB_Level'] = pd.qcut(res_df.index, q=5, labels=[5, 10, 15, 20, 25])
    
    samples = []
    for db in [5, 10, 15, 20, 25]:
        # Selection: Only 1 file per dB level that has a valid remediation (edit_dist > 0)
        subset = res_df[(res_df['dB_Level'] == db) & (res_df['edit_dist'] > 0)].head(1)
        samples.append(subset[['file', 'dB_Level']])
    
    final_list = pd.concat(samples)
    print("📋 HERO SAMPLES SELECTED (1 per dB):")
    print(final_list)
    
    final_list.to_csv("outputs/reports/synced_test_list.csv", index=False)
    return final_list

if __name__ == "__main__":
    get_test_samples()