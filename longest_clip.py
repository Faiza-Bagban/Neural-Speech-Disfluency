# import torchaudio
# import pandas as pd
# import os

# def find_longest_test_clips():
#     # Load your synced test list
#     test_list_path = "outputs/reports/subjective_results.csv"
#     if not os.path.exists(test_list_path):
#         print("❌ Error: subjective_results.csv not found.")
#         return

#     df = pd.read_csv(test_list_path)
#     durations = []

#     print("⏳ Calculating durations for the 25 test samples...")
#     for file in df['file']:
#         path = os.path.join("clips", file)
#         try:
#             # Use torchaudio.info for speed (doesn't load the whole file)
#             info = torchaudio.info(path)
#             duration = info.num_frames / info.sample_rate
#             durations.append(duration)
#         except Exception as e:
#             durations.append(0)
#             print(f"Error reading {file}: {e}")

#     df['Duration_Sec'] = durations
    
#     # Sort by Rating (High to Low) then Duration (Long to Short)
#     # We want a high rating AND long duration
#     # Note: You'll need to merge your ratings if they aren't in the CSV
#     df_sorted = df.sort_values(by=['Duration_Sec'], ascending=False)

#     print("\n--- 🏁 TOP 5 LONGEST TEST CLIPS ---")
#     print(df_sorted[['file', 'dB_Level', 'Duration_Sec']].head(5))

# if __name__ == "__main__":
#     find_longest_test_clips()



import pandas as pd
import torchaudio
import os

def clean_and_fetch_hero_samples():
    path = "outputs/reports/subjective_results.csv"
    if not os.path.exists(path):
        print(f"❌ Error: {path} not found.")
        return

    # 1. Manually parse the file to handle inconsistent columns
    cleaned_data = []
    with open(path, 'r') as f:
        header = f.readline().strip().split(',')
        for line in f:
            parts = line.strip().split(',')
            # If 3 parts, it's an old entry (no Participant_ID)
            if len(parts) == 3:
                cleaned_data.append(["Unknown"] + parts)
            # If 4 parts, it's a new entry (includes Participant_ID)
            elif len(parts) == 4:
                cleaned_data.append(parts)

    # Define standardized columns
    cols = ["Participant_ID", "dB_Level", "file", "Rating"]
    df = pd.DataFrame(cleaned_data, columns=cols)
    
    # Convert types
    df['dB_Level'] = pd.to_numeric(df['dB_Level'])
    df['Rating'] = pd.to_numeric(df['Rating'])

    # 2. Calculate Durations for the samples
    print("⏳ Calculating durations to identify the longest clips...")
    durations = []
    for file in df['file']:
        audio_path = os.path.join("clips", file)
        try:
            info = torchaudio.info(audio_path)
            durations.append(round(info.num_frames / info.sample_rate, 1))
        except:
            durations.append(0)
    
    df['Duration_Sec'] = durations

    # 3. Selection Strategy: 1 Best/Longest per dB
    # We sort by Duration (Longest) then Rating (Highest)
    hero_samples = df.sort_values(by=['Duration_Sec', 'Rating'], ascending=[False, False])
    hero_samples = hero_samples.groupby('dB_Level').head(1)

    print("\n--- 🏆 UPDATED HERO SAMPLES (1 per dB) ---")
    print(hero_samples[['dB_Level', 'file', 'Duration_Sec', 'Rating']])

    # Save to the synced list for your Phase 4 testing
    hero_samples[['file', 'dB_Level']].to_csv("outputs/reports/synced_test_list.csv", index=False)
    print("\n✅ New 'Hero' list saved to: outputs/reports/synced_test_list.csv")

if __name__ == "__main__":
    clean_and_fetch_hero_samples()
