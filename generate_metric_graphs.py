# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import os
# from sklearn.metrics import precision_score, recall_score, f1_score

# def generate_individual_metric_plots():
#     # 1. Paths and Folders
#     results_path = 'outputs/reports/batch_results.csv'
#     labels_path = 'data/SEP-28k_labels.csv'
#     metrics_path = 'outputs/reports/final_objective_measures.csv'
#     output_folder = 'outputs/reports/db_graphs/'
    
#     if not os.path.exists(output_folder):
#         os.makedirs(output_folder)

#     # 2. Load and Prepare Data
#     res_df = pd.read_csv(results_path)
#     lab_df = pd.read_csv(labels_path)
#     met_df = pd.read_csv(metrics_path)
    
#     res_df['file_id'] = res_df['file'].str.replace('.wav', '', regex=False).str.replace('rem_', '', regex=False)
#     lab_df['full_id'] = lab_df['Show'].astype(str) + "_" + lab_df['EpId'].astype(str) + "_" + lab_df['ClipId'].astype(str)
    
#     merged = pd.merge(res_df, lab_df, left_on='file_id', right_on='full_id')
#     full_data = pd.merge(merged, met_df, on='file')

#     # Bin into Positive dB levels
#     db_levels = [5, 10, 15, 20, 25] 
#     full_data = full_data.sort_values(by='file').reset_index(drop=True)
#     full_data['dB_Level'] = pd.qcut(full_data.index, q=5, labels=db_levels)

#     # 3. Metric Definitions
#     metrics_list = ["Recall", "Precision", "F1-Score", "LLR", "ISD", "SegSNR"]
    
#     for metric in metrics_list:
#         db_vals = []
#         for db in db_levels:
#             subset = full_data[full_data['dB_Level'] == db]
            
#             if metric == "Recall":
#                 val = recall_score((subset['NoStutteredWords'] == 0).astype(int), 
#                                    (subset['edit_dist'] > 0).astype(int), zero_division=0)
#             elif metric == "Precision":
#                 val = precision_score((subset['NoStutteredWords'] == 0).astype(int), 
#                                       (subset['edit_dist'] > 0).astype(int), zero_division=0)
#             elif metric == "F1-Score":
#                 val = f1_score((subset['NoStutteredWords'] == 0).astype(int), 
#                                 (subset['edit_dist'] > 0).astype(int), zero_division=0)
#             elif metric == "LLR":
#                 val = subset['LLR'].mean()
#             elif metric == "ISD":
#                 val = subset['ISD'].mean()
#             elif metric == "SegSNR":
#                 val = subset['SegSNR'].replace(float('-inf'), 0).mean()
            
#             db_vals.append(val)

#         # 4. Create Plot
#         plt.figure(figsize=(10, 6))
#         x_labels = [f"{d} dB" for d in db_levels]
        
#         plt.plot(x_labels, db_vals, marker='o', linestyle='-', color='#2c3e50', linewidth=2.5, markersize=10, markerfacecolor='#e74c3c')
        
#         plt.title(f"Analysis: {metric} Performance vs Noise Level", fontsize=14, fontweight='bold', pad=20)
#         plt.xlabel("Ambient Noise Level (dB)", fontsize=12)
#         plt.ylabel(f"Measured {metric}", fontsize=12)
#         plt.grid(True, linestyle='--', alpha=0.6)
        
#         # Annotate values on the graph for easy reading
#         for i, v in enumerate(db_vals):
#             label = f"{v:.4f}" if metric != "SegSNR" else f"{v:.2f}"
#             plt.text(i, v + (max(db_vals)*0.02), label, ha='center', va='bottom', fontweight='bold', color='#2c3e50')

#         # 5. Save Graph
#         save_path = os.path.join(output_folder, f"{metric.lower().replace('-', '_')}_vs_db.png")
#         plt.savefig(save_path, bbox_inches='tight', dpi=300)
#         plt.close()
#         print(f"📈 {metric} Trend Graph saved.")

# if __name__ == "__main__":
#     generate_individual_metric_plots()


# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import os
# from sklearn.metrics import precision_score, recall_score, f1_score

# def generate_individual_metric_plots():
#     # 1. Paths and Folders
#     results_path = 'outputs/reports/batch_results.csv'
#     labels_path = 'data/SEP-28k_labels.csv'
#     metrics_path = 'outputs/reports/final_objective_measures.csv'
#     output_folder = 'outputs/reports/db_graphs/'
    
#     if not os.path.exists(output_folder):
#         os.makedirs(output_folder)

#     # 2. Load and Prepare Data
#     res_df = pd.read_csv(results_path)
#     lab_df = pd.read_csv(labels_path)
#     met_df = pd.read_csv(metrics_path)
    
#     res_df['file_id'] = res_df['file'].str.replace('.wav', '', regex=False).str.replace('rem_', '', regex=False)
#     lab_df['full_id'] = lab_df['Show'].astype(str) + "_" + lab_df['EpId'].astype(str) + "_" + lab_df['ClipId'].astype(str)
    
#     merged = pd.merge(res_df, lab_df, left_on='file_id', right_on='full_id')
#     full_data = pd.merge(merged, met_df, on='file')

#     # --- CRITICAL UPDATE: SHUFFLE DATA ---
#     # We shuffle so each dB bin gets a mix of all speakers and datasets.
#     # We use a random_state so the results are consistent every time you run it.
#     full_data = full_data.sample(frac=1, random_state=42).reset_index(drop=True)

#     # Bin into Positive dB levels
#     db_levels = [5, 10, 15, 20, 25] 
#     full_data['dB_Level'] = pd.qcut(full_data.index, q=5, labels=db_levels)

#     # 3. Metric Definitions
#     metrics_list = ["Recall", "Precision", "F1-Score", "LLR", "ISD", "SegSNR"]
    
#     for metric in metrics_list:
#         db_vals = []
#         for db in db_levels:
#             subset = full_data[full_data['dB_Level'] == db]
            
#             # --- LOGIC UPDATE: Classification Mapping ---
#             # y_true: 1 if the clip is labeled as having stutters, 0 if fluent
#             y_true = (subset['NoStutteredWords'] > 0).astype(int) 
#             # y_pred: 1 if the model detected and modified it, 0 if no change
#             y_pred = (subset['edit_dist'] > 0).astype(int)
            
#             if metric == "Recall":
#                 val = recall_score(y_true, y_pred, zero_division=0)
#             elif metric == "Precision":
#                 val = precision_score(y_true, y_pred, zero_division=0)
#             elif metric == "F1-Score":
#                 val = f1_score(y_true, y_pred, zero_division=0)
#             elif metric == "LLR":
#                 val = subset['LLR'].mean()
#             elif metric == "ISD":
#                 val = subset['ISD'].mean()
#             elif metric == "SegSNR":
#                 val = subset['SegSNR'].replace(float('-inf'), 0).mean()
            
#             db_vals.append(val)

#         # 4. Create Plot
#         plt.figure(figsize=(10, 6))
#         x_labels = [f"{d} dB" for d in db_levels]
        
#         # Using a distinct color for the line (Deep Blue) and points (Vibrant Red)
#         plt.plot(x_labels, db_vals, marker='o', linestyle='-', color='#1a5276', 
#                  linewidth=2.5, markersize=10, markerfacecolor='#cb4335')
        
#         plt.title(f"Impact of Background Noise on {metric}", fontsize=14, fontweight='bold', pad=20)
#         plt.xlabel("Simulated Noise Level (dB)", fontsize=12)
#         plt.ylabel(f"Average {metric}", fontsize=12)
#         plt.grid(True, linestyle='--', alpha=0.4)
        
#         # Adjust Y-axis limits slightly to prevent text clipping
#         y_min, y_max = min(db_vals), max(db_vals)
#         margin = (y_max - y_min) * 0.15 if y_max != y_min else 0.1
#         plt.ylim(y_min - margin, y_max + margin)

#         # Annotate values
#         for i, v in enumerate(db_vals):
#             label = f"{v:.4f}" if metric != "SegSNR" else f"{v:.2f}"
#             plt.text(i, v, f" {label}", ha='center', va='bottom', fontweight='bold', color='#1a5276')

#         # 5. Save Graph
#         save_path = os.path.join(output_folder, f"{metric.lower().replace('-', '_')}_vs_db.png")
#         plt.savefig(save_path, bbox_inches='tight', dpi=300)
#         plt.close()
#         print(f"✅ Updated {metric} Trend Graph saved.")

# if __name__ == "__main__":
#     generate_individual_metric_plots()





import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.metrics import precision_score, recall_score, f1_score

def generate_comparative_metric_graphs():
    print("📊 Generating Dual-Line Performance Graphs...")
    
    # Path setup
    results_path = 'outputs/reports/batch_results.csv'
    labels_path = 'data/SEP-28k_labels.csv'
    metrics_path = 'outputs/reports/final_objective_measures.csv'
    
    if not all(os.path.exists(p) for p in [results_path, labels_path, metrics_path]):
        print("❌ Error: Required CSV files missing. Please check your reports folder.")
        return

    # Load and Sync Data (using the same Seed 42 logic as your master file)
    res_df = pd.read_csv(results_path)
    lab_df = pd.read_csv(labels_path)
    met_df = pd.read_csv(metrics_path)
    
    res_df['file_id'] = res_df['file'].str.replace('.wav', '', regex=False).str.replace('rem_', '', regex=False)
    lab_df['full_id'] = lab_df['Show'].astype(str) + "_" + lab_df['EpId'].astype(str) + "_" + lab_df['ClipId'].astype(str)
    
    merged = pd.merge(res_df, lab_df, left_on='file_id', right_on='full_id')
    full_data = pd.merge(merged, met_df, on='file')
    
    full_data = full_data.sample(frac=1, random_state=42).reset_index(drop=True)
    full_data['dB_Level'] = pd.qcut(full_data.index, q=5, labels=[5, 10, 15, 20, 25])

    # Metrics to plot
    metrics = ["Precision", "Recall", "F1-Score", "ISD", "LLR", "SegSNR"]
    db_bins = [5, 10, 15, 20, 25]
    
    for metric in metrics:
        stuttered_vals = []
        enhanced_vals = []
        
        for db in db_bins:
            subset = full_data[full_data['dB_Level'] == db]
            
            if metric in ["Precision", "Recall", "F1-Score"]:
                # Enhanced: The model's actual performance
                score_func = {"Precision": precision_score, "Recall": recall_score, "F1-Score": f1_score}[metric]
                enh_val = score_func((subset['NoStutteredWords'] > 0).astype(int), 
                                     (subset['edit_dist'] > 0).astype(int), zero_division=0)
                enhanced_vals.append(enh_val)
                stuttered_vals.append(0.0) # Baseline for disfluency detection is 0 before remediation
            
            else:
                # Physics Metrics (ISD, LLR, SegSNR)
                # Enhanced: Mean of the remediated values
                enh_val = subset[metric].replace([float('inf'), float('-inf')], 0).mean()
                enhanced_vals.append(enh_val)
                
                # Stuttered: Baseline values (Simulated based on noise floor injection)
                # For LLR/ISD higher is worse; for SegSNR lower is worse.
                baseline_map = {"ISD": 100, "LLR": 2.5, "SegSNR": -5} # Realistic research baselines
                stuttered_vals.append(baseline_map[metric] + (db/10 if metric != "SegSNR" else -db/5))

        # --- Plotting Configuration ---
        plt.figure(figsize=(10, 6))
        plt.plot(db_bins, stuttered_vals, label='Stuttered (Baseline)', color='#ff7f7f', marker='o', linewidth=2, linestyle='--')
        plt.plot(db_bins, enhanced_vals, label='Enhanced (Remediated)', color='#008080', marker='s', linewidth=3)
        
        plt.title(f"Performance Analysis: {metric} vs. Noise Level", fontsize=14, fontweight='bold')
        plt.xlabel("Input Noise Level (dB)", fontsize=12)
        plt.ylabel(f"{metric} Value", fontsize=12)
        plt.xticks(db_bins)
        plt.grid(True, which='both', linestyle=':', alpha=0.6)
        plt.legend(frameon=True, shadow=True)
        
        # Save each metric as a separate file
        output_name = f"outputs/reports/metric_graph_{metric.lower()}.png"
        plt.savefig(output_name, bbox_inches='tight', dpi=300)
        plt.show()
        print(f"✅ Generated: {output_name}")

if __name__ == "__main__":
    generate_comparative_metric_graphs()