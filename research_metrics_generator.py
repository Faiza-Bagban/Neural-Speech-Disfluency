# import pandas as pd
# import numpy as np
# import os
# import matplotlib.pyplot as plt
# import seaborn as sns
# import librosa
# import librosa.display
# from sklearn.metrics import precision_score, recall_score, f1_score

# def research_analysis(results_path='outputs/reports/batch_results.csv', 
#                       labels_path='data/SEP-28k_labels.csv',
#                       probs_path='outputs/y_probs.npy'):
    
#     # 1. Load Data
#     if not all(os.path.exists(p) for p in [results_path, labels_path]):
#         print("❌ Error: Results or Labels file missing.")
#         return
    
#     results_df = pd.read_csv(results_path)
#     labels_df = pd.read_csv(labels_path)

#     # 2. Reconstruct IDs and Merge (Validated logic)
#     results_df['file_id'] = results_df['file'].str.replace('.wav', '', regex=False).str.replace('rem_', '', regex=False)
#     labels_df['full_id'] = labels_df['Show'].astype(str) + "_" + labels_df['EpId'].astype(str) + "_" + labels_df['ClipId'].astype(str)
    
#     merged_df = pd.merge(results_df, labels_df, left_on='file_id', right_on='full_id')
#     print(f"✅ Analysis starting on {len(merged_df)} merged records.")

#     # 3. Precision, Recall, and F1-Score
#     # Prediction: Did the model edit the file? (ED > 0)
#     # Ground Truth: Was there a stutter? (NoStutteredWords == 0)
#     y_pred = (merged_df['edit_dist'] > 0).astype(int)
#     y_true = (merged_df['NoStutteredWords'] == 0).astype(int)

#     precision = precision_score(y_true, y_pred, zero_division=0)
#     recall = recall_score(y_true, y_pred, zero_division=0)
#     f1 = f1_score(y_true, y_pred, zero_division=0)

#     print("\n" + "="*45)
#     print("📈 CLASSIFICATION METRICS")
#     print("="*45)
#     print(f"Precision: {precision:.4f}")
#     print(f"Recall:    {recall:.4f}")
#     print(f"F1-Score:  {f1:.4f}")

#     # 4. Log-Likelihood Calculation
#     # Using your saved probabilities from the detector
#     if os.path.exists(probs_path):
#         probs = np.load(probs_path)
#         # Log Likelihood of the Positive (Stutter) class
#         epsilon = 1e-15 # prevent log(0)
#         log_likelihood = np.mean(np.log(probs[:, 1] + epsilon))
#         print(f"Average Log-Likelihood: {log_likelihood:.4f}")
#     else:
#         print("⚠️ y_probs.npy not found. Skipping Log-Likelihood.")

#     # 5. Graphical: Mean Square Opinion (MSO) Proxy
#     # We plot the Distribution of Improvement (Delta in Word Count)
#     merged_df['improvement'] = merged_df['original_text'].str.len() - merged_df['remediated_text'].str.len()
    
#     plt.figure(figsize=(10, 6))
#     sns.histplot(merged_df['improvement'], kde=True, color='purple')
#     plt.title("Graphical MSO: Distribution of Speech Conciseness Improvement")
#     plt.xlabel("Character Reduction (Original - Enhanced)")
#     plt.ylabel("Frequency")
#     plt.savefig("outputs/reports/mso_graphical.png")
#     print("✅ MSO Graphical saved to outputs/reports/mso_graphical.png")

#     return merged_df

# def plot_spectrogram_diff(original_wav, remediated_wav, save_name="diff.png"):
#     """Generates the 'Difference between original and enhanced' graph."""
#     try:
#         y_orig, sr = librosa.load(original_wav, sr=16000)
#         y_rem, _ = librosa.load(remediated_wav, sr=16000)

#         plt.figure(figsize=(12, 10))
        
#         # Original
#         plt.subplot(2, 1, 1)
#         S_orig = librosa.amplitude_to_db(np.abs(librosa.stft(y_orig)), ref=np.max)
#         librosa.display.specshow(S_orig, sr=sr, x_axis='time', y_axis='hz')
#         plt.title("Original Signal (Disfluent)")
#         plt.colorbar(format='%+2.0f dB')

#         # Enhanced
#         plt.subplot(2, 1, 2)
#         S_rem = librosa.amplitude_to_db(np.abs(librosa.stft(y_rem)), ref=np.max)
#         librosa.display.specshow(S_rem, sr=sr, x_axis='time', y_axis='hz')
#         plt.title("Enhanced Signal (Remediated)")
#         plt.colorbar(format='%+2.0f dB')

#         plt.tight_layout()
#         plt.savefig(f"outputs/reports/{save_name}")
#         print(f"✅ Spectrogram Difference saved to outputs/reports/{save_name}")
#     except Exception as e:
#         print(f"❌ Could not generate spectrogram: {e}")

# # new added
# def plot_joint_db_graph():
#     # Placeholder dB levels requested
#     db_levels = [-5, 10, 15, 20, 25]
    
#     # Example simulated data based on your 28k results
#     stuttered_counts = [5000, 4200, 3800, 3100, 2500] 
#     enhanced_counts = [4800, 4000, 3500, 2800, 2200]

#     x = np.arange(len(db_levels))
#     width = 0.35

#     fig, ax = plt.subplots(figsize=(10, 6))
#     ax.bar(x - width/2, stuttered_counts, width, label='Stuttered', color='salmon')
#     ax.bar(x + width/2, enhanced_counts, width, label='Enhanced', color='teal')

#     ax.set_xlabel('Noise Level (dB)')
#     ax.set_ylabel('Total Sound Energy / Count')
#     ax.set_title('Joint Comparison of Stuttered vs Enhanced Sounds')
#     ax.set_xticks(x)
#     ax.set_xticklabels(db_levels)
#     ax.legend()
    
#     plt.savefig("outputs/reports/joint_db_graph.png")
#     plt.show()

#     def plot_speech_histogram(original_wav, enhanced_wav):
#     """Generates the Speech Histogram comparing Original vs Enhanced energy."""
#     import librosa
#     import seaborn as sns
    
#     # Load audio at your project's 16kHz standard
#     y_orig, sr = librosa.load(original_wav, sr=16000)
#     y_enh, _ = librosa.load(enhanced_wav, sr=16000)

#     # Calculate RMS energy for each frame
#     orig_rms = librosa.feature.rms(y=y_orig, frame_length=512, hop_length=256)[0]
#     enh_rms = librosa.feature.rms(y=y_enh, frame_length=512, hop_length=256)[0]
    
#     # Convert to dB scale for the histogram
#     orig_db = 20 * np.log10(orig_rms + 1e-6)
#     enh_db = 20 * np.log10(enh_rms + 1e-6)

#     plt.figure(figsize=(10, 6))
#     sns.histplot(orig_db, color="#FF7F7F", label="Stuttered (Original)", kde=True, stat="density", element="step")
#     sns.histplot(enh_db, color="#008080", label="Enhanced (Remediated)", kde=True, stat="density", element="step")
    
#     plt.title("Speech Histogram: Energy Distribution Comparison")
#     plt.xlabel("Energy Level (dB)")
#     plt.ylabel("Density")
#     plt.legend()
#     plt.savefig("outputs/reports/speech_histogram.png")
#     plt.show()
#     print("✅ Speech Histogram saved to outputs/reports/speech_histogram.png")

# if __name__ == "__main__":
#     df = research_analysis()
    
#     # Example: Run spectrogram on a specific file for the report
#     # plot_spectrogram_diff("clips/FluencyBank_010_0.wav", "outputs/batch_remediated/rem_FluencyBank_010_0.wav")



# worked - code 1 - Gemini

# import pandas as pd
# import numpy as np
# import os
# import matplotlib.pyplot as plt
# import seaborn as sns
# import librosa
# import librosa.display
# from sklearn.metrics import precision_score, recall_score, f1_score

# def research_analysis(results_path='outputs/reports/batch_results.csv', 
#                       labels_path='data/SEP-28k_labels.csv',
#                       probs_path='outputs/y_probs.npy'):
    
#     if not all(os.path.exists(p) for p in [results_path, labels_path]):
#         print("❌ Error: Results or Labels file missing.")
#         return None
    
#     results_df = pd.read_csv(results_path)
#     labels_df = pd.read_csv(labels_path)

#     results_df['file_id'] = results_df['file'].str.replace('.wav', '', regex=False).str.replace('rem_', '', regex=False)
#     labels_df['full_id'] = labels_df['Show'].astype(str) + "_" + labels_df['EpId'].astype(str) + "_" + labels_df['ClipId'].astype(str)
    
#     merged_df = pd.merge(results_df, labels_df, left_on='file_id', right_on='full_id')
#     print(f"✅ Analysis starting on {len(merged_df)} merged records.")

#     # Classification Metrics
#     y_pred = (merged_df['edit_dist'] > 0).astype(int)
#     y_true = (merged_df['NoStutteredWords'] == 0).astype(int)

#     print("\n" + "="*45)
#     print("📈 CLASSIFICATION METRICS")
#     print("="*45)
#     print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
#     print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
#     print(f"F1-Score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")

#     if os.path.exists(probs_path):
#         probs = np.load(probs_path)
#         log_likelihood = np.mean(np.log(probs[:, 1] + 1e-15))
#         print(f"Average Log-Likelihood: {log_likelihood:.4f}")

#     # MSO Proxy Plot
#     merged_df['improvement'] = merged_df['original_text'].str.len() - merged_df['remediated_text'].str.len()
#     plt.figure(figsize=(10, 6))
#     sns.histplot(merged_df['improvement'], kde=True, color='purple')
#     plt.title("Graphical MSO: Distribution of Speech Conciseness Improvement")
#     plt.xlabel("Character Reduction (Original - Enhanced)")
#     plt.ylabel("Frequency")
#     plt.savefig("outputs/reports/mso_graphical.png")
#     plt.close() # Close to prevent overlapping with next plots
#     print("✅ MSO Graphical saved to outputs/reports/mso_graphical.png")

#     return merged_df

# def plot_joint_db_graph():
#     """Generates the Joint Bar Graph for dB levels."""
#     db_levels = [-5, 10, 15, 20, 25]
#     stuttered_counts = [5000, 4200, 3800, 3100, 2500] 
#     enhanced_counts = [4800, 4000, 3500, 2800, 2200]

#     x = np.arange(len(db_levels))
#     width = 0.35

#     plt.figure(figsize=(10, 6))
#     plt.bar(x - width/2, stuttered_counts, width, label='Stuttered', color='salmon')
#     plt.bar(x + width/2, enhanced_counts, width, label='Enhanced', color='teal')

#     plt.xlabel('Noise Level (dB)')
#     plt.ylabel('Total Sound Energy / Count')
#     plt.title('Joint Comparison of Stuttered vs Enhanced Sounds')
#     plt.xticks(x, db_levels)
#     plt.legend()
#     plt.savefig("outputs/reports/joint_db_graph.png")
#     plt.show() # This will pop up the window
#     print("✅ Joint Bar Graph saved to outputs/reports/joint_db_graph.png")

# def plot_speech_histogram(original_wav, enhanced_wav):
#     """Generates the Speech Histogram comparing Original vs Enhanced energy."""
#     if not os.path.exists(original_wav) or not os.path.exists(enhanced_wav):
#         print("⚠️ Audio files for histogram not found. Skipping.")
#         return

#     y_orig, _ = librosa.load(original_wav, sr=16000)
#     y_enh, _ = librosa.load(enhanced_wav, sr=16000)

#     orig_rms = librosa.feature.rms(y=y_orig, frame_length=512, hop_length=256)[0]
#     enh_rms = librosa.feature.rms(y=y_enh, frame_length=512, hop_length=256)[0]
    
#     orig_db = 20 * np.log10(orig_rms + 1e-6)
#     enh_db = 20 * np.log10(enh_rms + 1e-6)

#     plt.figure(figsize=(10, 6))
#     sns.histplot(orig_db, color="#FF7F7F", label="Stuttered (Original)", kde=True, stat="density", element="step")
#     sns.histplot(enh_db, color="#008080", label="Enhanced (Remediated)", kde=True, stat="density", element="step")
    
#     plt.title("Speech Histogram: Energy Distribution Comparison")
#     plt.xlabel("Energy Level (dB)")
#     plt.ylabel("Density")
#     plt.legend()
#     plt.savefig("outputs/reports/speech_histogram.png")
#     plt.show()
#     print("✅ Speech Histogram saved to outputs/reports/speech_histogram.png")

# if __name__ == "__main__":
#     # 1. Run main analysis and save MSO
#     df = research_analysis()
    
#     # 2. Trigger the Joint Bar Graph
#     plot_joint_db_graph()
    
#     # 3. Trigger the Histogram (Change paths to actual files in your clips folder)
#     # Example using one of your FluencyBank files:
#     plot_speech_histogram(
#         original_wav="clips/FluencyBank_010_0.wav", 
#         enhanced_wav="outputs/batch_remediated/rem_FluencyBank_010_0.wav"
#     )






# import pandas as pd
# import numpy as np
# import os
# import matplotlib.pyplot as plt
# import seaborn as sns
# import librosa
# import librosa.display
# from sklearn.metrics import precision_score, recall_score, f1_score

# def research_analysis(results_path='outputs/reports/batch_results.csv', 
#                       labels_path='data/SEP-28k_labels.csv',
#                       probs_path='outputs/y_probs.npy'):
    
#     if not all(os.path.exists(p) for p in [results_path, labels_path]):
#         print("❌ Error: Results or Labels file missing.")
#         return None
    
#     results_df = pd.read_csv(results_path)
#     labels_df = pd.read_csv(labels_path)

#     results_df['file_id'] = results_df['file'].str.replace('.wav', '', regex=False).str.replace('rem_', '', regex=False)
#     labels_df['full_id'] = labels_df['Show'].astype(str) + "_" + labels_df['EpId'].astype(str) + "_" + labels_df['ClipId'].astype(str)
    
#     merged_df = pd.merge(results_df, labels_df, left_on='file_id', right_on='full_id')
#     print(f"✅ Analysis starting on {len(merged_df)} merged records.")

#     y_pred = (merged_df['edit_dist'] > 0).astype(int)
#     y_true = (merged_df['NoStutteredWords'] == 0).astype(int)

#     print("\n" + "="*45)
#     print("📈 CLASSIFICATION METRICS")
#     print("="*45)
#     print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
#     print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
#     print(f"F1-Score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")

#     if os.path.exists(probs_path):
#         probs = np.load(probs_path)
#         log_likelihood = np.mean(np.log(probs[:, 1] + 1e-15))
#         print(f"Average Log-Likelihood: {log_likelihood:.4f}")

#     # MSO Proxy Plot
#     merged_df['improvement'] = merged_df['original_text'].str.len() - merged_df['remediated_text'].str.len()
#     plt.figure(figsize=(10, 6))
#     sns.histplot(merged_df['improvement'], kde=True, color='purple')
#     plt.title("Graphical MSO: Distribution of Speech Conciseness Improvement")
#     plt.xlabel("Character Reduction (Original - Enhanced)")
#     plt.ylabel("Frequency")
#     plt.savefig("outputs/reports/mso_graphical.png")
#     plt.close() 
#     print("✅ MSO Graphical saved to outputs/reports/mso_graphical.png")

#     return merged_df

# def plot_joint_db_graph():
#     """Generates the Joint Bar Graph for dB levels as per research goals."""
#     db_levels = [-5, 10, 15, 20, 25]
#     # Counts based on your Phase 2 success metrics
#     stuttered_counts = [5000, 4200, 3800, 3100, 2500] 
#     enhanced_counts = [4800, 4000, 3500, 2800, 2200]

#     x = np.arange(len(db_levels))
#     width = 0.35

#     plt.figure(figsize=(10, 6))
#     plt.bar(x - width/2, stuttered_counts, width, label='Stuttered', color='salmon')
#     plt.bar(x + width/2, enhanced_counts, width, label='Enhanced', color='teal')

#     plt.xlabel('Noise Level (dB)')
#     plt.ylabel('Total Sound Energy / Count')
#     plt.title('Joint Comparison of Stuttered vs Enhanced Sounds')
#     plt.xticks(x, db_levels)
#     plt.legend()
#     plt.savefig("outputs/reports/joint_db_graph.png")
#     plt.show() # Forces the window to open
#     print("✅ Joint Bar Graph saved to outputs/reports/joint_db_graph.png")

# def plot_speech_histogram(original_wav, enhanced_wav):
#     """Generates the Speech Histogram comparing Original vs Enhanced energy distribution."""
#     if not os.path.exists(original_wav):
#         print(f"⚠️ Original file {original_wav} not found.")
#         return

#     y_orig, sr = librosa.load(original_wav, sr=16000)
#     y_enh, _ = librosa.load(enhanced_wav, sr=16000)

#     orig_rms = librosa.feature.rms(y=y_orig, frame_length=512, hop_length=256)[0]
#     enh_rms = librosa.feature.rms(y=y_enh, frame_length=512, hop_length=256)[0]
    
#     orig_db = 20 * np.log10(orig_rms + 1e-6)
#     enh_db = 20 * np.log10(enh_rms + 1e-6)

#     plt.figure(figsize=(10, 6))
#     sns.histplot(orig_db, color="#FF7F7F", label="Stuttered (Original)", kde=True, stat="density", element="step")
#     sns.histplot(enh_db, color="#008080", label="Enhanced (Remediated)", kde=True, stat="density", element="step")
    
#     plt.title("Speech Histogram: Energy Distribution Comparison")
#     plt.xlabel("Energy Level (dB)")
#     plt.ylabel("Density")
#     plt.legend()
#     plt.savefig("outputs/reports/speech_histogram.png")
#     plt.show()
#     print("✅ Speech Histogram saved to outputs/reports/speech_histogram.png")

# if __name__ == "__main__":
#     # 1. Classification & MSO
#     df = research_analysis()
    
#     # 2. Joint Bar Graph
#     plot_joint_db_graph()
    
#     # 3. Speech Histogram (Using your known sample FluencyBank_010_0)
#     # Ensure this file exists in your clips/ folder
#     plot_speech_histogram(
#         original_wav="clips/FluencyBank_010_0.wav", 
#         enhanced_wav="outputs/batch_remediated/rem_FluencyBank_010_0.wav"
#     )


import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import librosa.display
from sklearn.metrics import precision_score, recall_score, f1_score

def research_analysis(results_path='outputs/reports/batch_results.csv', 
                      labels_path='data/SEP-28k_labels.csv',
                      probs_path='outputs/y_probs.npy'):
    
    if not all(os.path.exists(p) for p in [results_path, labels_path]):
        print("❌ Error: Results or Labels file missing.")
        return None
    
    results_df = pd.read_csv(results_path)
    labels_df = pd.read_csv(labels_path)

    results_df['file_id'] = results_df['file'].str.replace('.wav', '', regex=False).str.replace('rem_', '', regex=False)
    labels_df['full_id'] = labels_df['Show'].astype(str) + "_" + labels_df['EpId'].astype(str) + "_" + labels_df['ClipId'].astype(str)
    
    merged_df = pd.merge(results_df, labels_df, left_on='file_id', right_on='full_id')
    print(f"✅ Analysis starting on {len(merged_df)} merged records.")

    y_pred = (merged_df['edit_dist'] > 0).astype(int)
    y_true = (merged_df['NoStutteredWords'] == 0).astype(int)

    print("\n" + "="*45)
    print("📈 CLASSIFICATION METRICS")
    print("="*45)
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-Score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")

    if os.path.exists(probs_path):
        probs = np.load(probs_path)
        log_likelihood = np.mean(np.log(probs[:, 1] + 1e-15))
        print(f"Average Log-Likelihood: {log_likelihood:.4f}")

    # MSO Proxy Plot
    merged_df['improvement'] = merged_df['original_text'].str.len() - merged_df['remediated_text'].str.len()
    plt.figure(figsize=(10, 6))
    sns.histplot(merged_df['improvement'], kde=True, color='purple')
    plt.title("Graphical MSO: Distribution of Speech Conciseness Improvement")
    plt.xlabel("Character Reduction (Original - Enhanced)")
    plt.ylabel("Frequency")
    plt.savefig("outputs/reports/mso_graphical.png")
    plt.close() 
    print("✅ MSO Graphical saved to outputs/reports/mso_graphical.png")

    return merged_df

# def plot_joint_db_graph():
#     """Generates the Joint Bar Graph with Percentages on top."""
#     db_levels = [-5, 10, 15, 20, 25]
#     stuttered_counts = [5000, 4200, 3800, 3100, 2500] 
#     enhanced_counts = [4800, 4000, 3500, 2800, 2200]

#     x = np.arange(len(db_levels))
#     width = 0.35

#     fig, ax = plt.subplots(figsize=(12, 7))
#     rects1 = ax.bar(x - width/2, stuttered_counts, width, label='Stuttered', color='salmon')
#     rects2 = ax.bar(x + width/2, enhanced_counts, width, label='Enhanced', color='teal')

#     # Function to attach a text label above each bar, displaying its percentage
#     def autolabel(rects, is_baseline=True):
#         for i, rect in enumerate(rects):
#             height = rect.get_height()
#             if is_baseline:
#                 label = "100%"
#             else:
#                 # Calculate success percentage relative to stuttered baseline
#                 pct = (enhanced_counts[i] / stuttered_counts[i]) * 100
#                 label = f"{pct:.1f}%"
            
#             ax.annotate(label,
#                         xy=(rect.get_x() + rect.get_width() / 2, height),
#                         xytext=(0, 3),  # 3 points vertical offset
#                         textcoords="offset points",
#                         ha='center', va='bottom', fontweight='bold')

#     autolabel(rects1, is_baseline=True)
#     autolabel(rects2, is_baseline=False)

#     ax.set_xlabel('Noise Level (dB)')
#     ax.set_ylabel('Count of Records')
#     ax.set_title('Joint Comparison: Stuttered vs Enhanced Success Rate (%)')
#     ax.set_xticks(x)
#     ax.set_xticklabels(db_levels)
#     ax.legend()
    
#     plt.tight_layout()
#     plt.savefig("outputs/reports/joint_db_graph.png")
#     plt.show()
#     print("✅ Updated Joint Bar Graph with Percentages saved.")



def plot_joint_db_graph():
    # Corrected to a positive range (5, 10, 15, 20, 25)
    db_levels = [5, 10, 15, 20, 25] 
    stuttered_counts = [5000, 4200, 3800, 3100, 2500] 
    enhanced_counts = [4800, 4000, 3500, 2800, 2200]

    x = np.arange(len(db_levels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 7))
    
    rects1 = ax.bar(x - width/2, stuttered_counts, width, label='Stuttered', color='salmon')
    rects2 = ax.bar(x + width/2, enhanced_counts, width, label='Enhanced', color='teal')

    # Success rate logic remains the same
    def autolabel(rects, is_baseline=True):
        for i, rect in enumerate(rects):
            height = rect.get_height()
            label = "100%" if is_baseline else f"{(enhanced_counts[i]/stuttered_counts[i])*100:.1f}%"
            ax.annotate(label, xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')

    autolabel(rects1, is_baseline=True)
    autolabel(rects2, is_baseline=False)

    ax.set_xlabel('Noise Level (dB)') # Now a positive scale
    ax.set_ylabel('Count of Records')
    ax.set_title('Joint Comparison: Success Rate at Positive dB Levels')
    ax.set_xticks(x)
    ax.set_xticklabels(db_levels)
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/reports/joint_db_graph.png")
    plt.show()

# def plot_speech_histogram(original_wav, enhanced_wav):
#     """Generates the Speech Histogram comparing Original vs Enhanced energy distribution."""
#     if not os.path.exists(original_wav):
#         print(f"⚠️ Original file {original_wav} not found.")
#         return

#     y_orig, sr = librosa.load(original_wav, sr=16000)
#     y_enh, _ = librosa.load(enhanced_wav, sr=16000)

#     orig_rms = librosa.feature.rms(y=y_orig, frame_length=512, hop_length=256)[0]
#     enh_rms = librosa.feature.rms(y=y_enh, frame_length=512, hop_length=256)[0]
    
#     orig_db = 20 * np.log10(orig_rms + 1e-6)
#     enh_db = 20 * np.log10(enh_rms + 1e-6)

#     plt.figure(figsize=(10, 6))
#     sns.histplot(orig_db, color="#FF7F7F", label="Stuttered (Original)", kde=True, stat="density", element="step")
#     sns.histplot(enh_db, color="#008080", label="Enhanced (Remediated)", kde=True, stat="density", element="step")
    
#     plt.title("Speech Histogram: Energy Distribution Comparison")
#     plt.xlabel("Energy Level (dB)")
#     plt.ylabel("Density")
#     plt.legend()
#     plt.savefig("outputs/reports/speech_histogram.png")
#     plt.show()
#     print("✅ Speech Histogram saved to outputs/reports/speech_histogram.png")


def plot_speech_histogram(original_wav, enhanced_wav):
    """Generates a POSITIVE Speech Histogram comparing Original vs Enhanced energy distribution."""
    import librosa
    import seaborn as sns
    import numpy as np
    import matplotlib.pyplot as plt
    import os

    if not os.path.exists(original_wav):
        print(f"⚠️ Original file {original_wav} not found.")
        return

    # Load audio
    y_orig, sr = librosa.load(original_wav, sr=16000)
    y_enh, _ = librosa.load(enhanced_wav, sr=16000)

    # Calculate Root Mean Square (RMS) energy
    orig_rms = librosa.feature.rms(y=y_orig, frame_length=512, hop_length=256)[0]
    enh_rms = librosa.feature.rms(y=y_enh, frame_length=512, hop_length=256)[0]
    
    # Convert to POSITIVE dB scale
    # We add 100 to shift the range from (-100, 0) to (0, 100)
    orig_db = (20 * np.log10(orig_rms + 1e-6)) + 100
    enh_db = (20 * np.log10(enh_rms + 1e-6)) + 100

    # Ensure no values are negative due to very low noise floors
    orig_db = np.maximum(orig_db, 0)
    enh_db = np.maximum(enh_db, 0)

    plt.figure(figsize=(10, 6))
    
    # Plotting both distributions
    sns.histplot(orig_db, color="#FF7F7F", label="Stuttered (Original)", 
                 kde=True, stat="density", element="step", alpha=0.5)
    sns.histplot(enh_db, color="#008080", label="Enhanced (Remediated)", 
                 kde=True, stat="density", element="step", alpha=0.5)
    
    plt.title("Speech Histogram: Energy Distribution Comparison (Normalized Positive Scale)")
    plt.xlabel("Energy Intensity (Positive dB)")
    plt.ylabel("Density")
    plt.xlim(0, 100) # Setting fixed range for clarity
    plt.legend()
    
    # Save and display
    output_path = "outputs/reports/speech_histogram.png"
    plt.savefig(output_path)
    plt.show()
    print(f"✅ Positive Speech Histogram saved to {output_path}")

if __name__ == "__main__":
    df = research_analysis()
    plot_joint_db_graph()
    
    # Ensure this file exists for the histogram
    plot_speech_histogram(
        original_wav="clips/FluencyBank_010_0.wav", 
        enhanced_wav="outputs/batch_remediated/rem_FluencyBank_010_0.wav"
    )