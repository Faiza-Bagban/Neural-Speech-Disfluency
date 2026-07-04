# import torch
# import torchaudio
# import whisper
# from torch import nn


# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# SR = 16000
# CHUNK_SEC = 0.5
# CHUNK_SIZE = int(SR * CHUNK_SEC)


# # ---- Same architecture as training ---- #

# class WhisperClassifier(nn.Module):
#     def __init__(self):
#         super().__init__()

#         self.whisper = whisper.load_model("base").encoder
#         for p in self.whisper.parameters():
#             p.requires_grad = False

#         self.head = nn.Sequential(
#             nn.Linear(512, 256),
#             nn.ReLU(),
#             nn.Linear(256, 2)
#         )

#     def forward(self, audio):
#         target_len = whisper.audio.N_SAMPLES

#         if audio.shape[1] < target_len:
#             pad = target_len - audio.shape[1]
#             audio = torch.nn.functional.pad(audio, (0, pad))

#         mel = whisper.log_mel_spectrogram(audio)

#         with torch.no_grad():
#             feat = self.whisper(mel)

#         pooled = feat.mean(dim=1)
#         return self.head(pooled)


# # ---- Remediation ---- #

# def split_audio(audio):
#     chunks = []
#     for start in range(0, len(audio), CHUNK_SIZE):
#         chunk = audio[start:start + CHUNK_SIZE]

#         if len(chunk) < CHUNK_SIZE:
#             pad = CHUNK_SIZE - len(chunk)
#             chunk = torch.nn.functional.pad(chunk, (0, pad))

#         chunks.append(chunk)

#     return chunks


# def main():
#     print("Using device:", DEVICE)

#     model = WhisperClassifier().to(DEVICE)
#     model.load_state_dict(
#         torch.load("outputs/whisper_chunks/chunk_model.pt")
#     )
#     model.eval()

#     path = input("Enter audio file path: ")

#     waveform, sr = torchaudio.load(path)

#     if sr != SR:
#         waveform = torchaudio.functional.resample(waveform, sr, SR)

#     audio = waveform.mean(dim=0)

#     chunks = split_audio(audio)

#     fluent_chunks = []

#     with torch.no_grad():
#         for chunk in chunks:
#             # inp = chunk.unsqueeze(0).to(DEVICE)
#             # # logits = model(inp)
#             # # pred = torch.argmax(logits, dim=1).item()

#             # # if pred == 0:  # fluent
#             # #     fluent_chunks.append(chunk)

#             # logits = model(inp)
#             # probs = torch.softmax(logits, dim=1)[0]

#             # # prob of disfluency
#             # p_dis = probs[1].item()

#             # # allow mildly disfluent chunks
#             # if p_dis < 0.65:
#             #     fluent_chunks.append(chunk)

#             energy = torch.mean(chunk.abs()).item()

#             # silence threshold
#             if energy < 0.004:
#                 continue  # drop silence only

#             # keep speech always
#             fluent_chunks.append(chunk)



#     if len(fluent_chunks) == 0:
#         print("No fluent chunks detected.")
#         return

#     corrected = torch.cat(fluent_chunks)

#     torchaudio.save("corrected_whisper.wav",
#                     corrected.unsqueeze(0),
#                     SR)

#     print("Saved → corrected_whisper.wav")


# if __name__ == "__main__":
#     main()




# Gemini code

# import whisper
# import torch
# from jiwer import wer
# import os

# def run_whisper_comparison(original_path, remediated_path, ground_truth_text=None):
#     """
#     Transcribes both versions and calculates WER improvement.
#     """
#     # 1. Load the Whisper Model (using 'base' for speed)
#     print("--- Loading Whisper Model ---")
#     model = whisper.load_model("base")

#     # 2. Transcribe Original
#     print(f"Transcribing Original: {original_path}")
#     result_orig = model.transcribe(original_path)
#     text_orig = result_orig['text'].strip()

#     # 3. Transcribe Remediated
#     print(f"Transcribing Remediated: {remediated_path}")
#     result_rem = model.transcribe(remediated_path)
#     text_rem = result_rem['text'].strip()

#     print("\n" + "="*30)
#     print(f"ORIGINAL:   {text_orig}")
#     print(f"REMEDIATED: {text_rem}")
#     print("="*30)

#     # 4. Calculate WER (If ground truth is provided)
#     if ground_truth_text:
#         wer_orig = wer(ground_truth_text, text_orig)
#         wer_rem = wer(ground_truth_text, text_rem)
#         improvement = wer_orig - wer_rem

#         print(f"Original WER:   {wer_orig:.4f}")
#         print(f"Remediated WER: {wer_rem:.4f}")
#         print(f"WER Improvement: {improvement:.4f} " + ("✅" if improvement > 0 else "❌"))
    
#     return text_orig, text_rem

# if __name__ == "__main__":
#     # Define your paths based on your previous success
#     orig_file = os.path.join("clips", "FluencyBank_010_0.wav")
#     rem_file = "outputs/remediated_phase2.wav"
    
#     # You can manually add the ground truth text from your CSV here for testing
#     # Example: "I really want to go to the store."
#     truth = None 

#     if os.path.exists(rem_file):
#         run_whisper_comparison(orig_file, rem_file, ground_truth_text=truth)
#     else:
#         print("❌ Remediated file not found. Run remediate.py first.")






# import whisper
# import torch
# import pandas as pd
# from jiwer import wer
# import os

# def get_ground_truth(file_name, csv_path="data/SEP-28k_labels.csv"):
#     """
#     Reconstructs the clip ID and fetches the ground truth text from the CSV.
#     """
#     if not os.path.exists(csv_path):
#         return "CSV not found"

#     df = pd.read_csv(csv_path)
    
#     # SEP-28k filenames are usually: ShowName_EpisodeID_ClipID.wav
#     # We strip the .wav and match against the combined ID columns
#     clip_id_to_find = file_name.replace(".wav", "")
    
#     # Construct the ID from the CSV columns for matching
#     df['combined_id'] = df['show'] + "_" + df['epId'].astype(str) + "_" + df['clipId'].astype(str)
    
#     match = df[df['combined_id'] == clip_id_to_find]
    
#     if not match.empty:
#         # Note: If your CSV uses a different column name like 'transcription', change it here
#         return match['text'].values[0] if 'text' in match.columns else "Text column missing"
    
#     return "Ground truth not found"

# def run_whisper_comparison(original_path, remediated_path, ground_truth_text=None):
#     """
#     Transcribes both versions and calculates WER improvement.
#     """
#     # 1. Load the Whisper Model
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     print(f"--- Loading Whisper Model (Device: {device}) ---")
#     model = whisper.load_model("base").to(device)

#     # 2. Transcribe
#     print(f"Transcribing Original: {original_path}")
#     text_orig = model.transcribe(original_path)['text'].strip()

#     print(f"Transcribing Remediated: {remediated_path}")
#     text_rem = model.transcribe(remediated_path)['text'].strip()

#     print("\n" + "="*50)
#     print(f"GROUND TRUTH: {ground_truth_text if ground_truth_text else 'N/A'}")
#     print(f"ORIGINAL:     {text_orig}")
#     print(f"REMEDIATED:   {text_rem}")
#     print("="*50)

#     # 3. Calculate Word Error Rate (WER)
#     if ground_truth_text and ground_truth_text != "Ground truth not found":
#         wer_orig = wer(ground_truth_text, text_orig)
#         wer_rem = wer(ground_truth_text, text_rem)
#         improvement = (wer_orig - wer_rem) * 100 # In percentage

#         print(f"Original WER:   {wer_orig:.2%}")
#         print(f"Remediated WER: {wer_rem:.2%}")
#         print(f"WER Change:     {improvement:+.2f}% " + ("✅ (Better)" if improvement > 0 else "❌ (Worse)"))
    
#     return text_orig, text_rem

# if __name__ == "__main__":
#     file_name = "FluencyBank_010_0.wav"
#     orig_file = os.path.join("clips", file_name)
#     rem_file = "outputs/remediated_phase2.wav"
    
#     # Automatically pull truth from CSV
#     truth = get_ground_truth(file_name)

#     if os.path.exists(rem_file):
#         run_whisper_comparison(orig_file, rem_file, ground_truth_text=truth)
#     else:
#         print("❌ Remediated file not found. Run remediate.py first.")





# import whisper
# import torch
# from jiwer import wer
# import os

# def run_silver_standard_eval(original_path, remediated_path):
#     """
#     Evaluates remediation by comparing two Whisper transcriptions.
#     """
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     print(f"--- Loading Whisper Model (Device: {device}) ---")
#     model = whisper.load_model("base").to(device)

#     # 1. Get the 'Verbatim' transcription (what Whisper hears with stutters)
#     print(f"Transcribing Original: {original_path}")
#     text_orig = model.transcribe(original_path)['text'].strip()

#     # 2. Get the 'Remediated' transcription (post-surgery)
#     print(f"Transcribing Remediated: {remediated_path}")
#     text_rem = model.transcribe(remediated_path)['text'].strip()

#     # 3. Calculate "Fluency Gain" 
#     # We treat the original text as the 'reference' to see how much was changed/cleaned
#     change_score = wer(text_orig, text_rem)

#     print("\n" + "="*50)
#     print(f"WHISPER (ORIGINAL):   {text_orig}")
#     print(f"WHISPER (REMEDIATED): {text_rem}")
#     print("="*50)
    
#     print(f"Transcription Edit Distance: {change_score:.2f}")
#     if text_orig.lower() == text_rem.lower():
#         print("💡 Result: No semantic change detected (Safe remediation).")
#     else:
#         print("🔍 Result: Speech was modified. Check for 'over-editing'.")

#     return text_orig, text_rem

# if __name__ == "__main__":
#     orig_file = os.path.join("clips", "FluencyBank_010_0.wav")
#     rem_file = "outputs/remediated_phase2.wav"
    
#     if os.path.exists(rem_file):
#         run_silver_standard_eval(orig_file, rem_file)
#     else:
#         print("❌ Remediated file not found. Run remediate.py first.")



import whisper
import torch
from jiwer import wer
import os
import re

def normalize_text(text):
    # Lowercase and remove punctuation
    text = text.lower()
    return re.sub(r'[^\w\s]', '', text).strip()

def run_silver_standard_eval(original_path, remediated_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model("base").to(device)

    text_orig_raw = model.transcribe(original_path)['text']
    text_rem_raw = model.transcribe(remediated_path)['text']

    # NORMALIZE before calculating Edit Distance
    text_orig = normalize_text(text_orig_raw)
    text_rem = normalize_text(text_rem_raw)

    change_score = wer(text_orig, text_rem)

    print("\n" + "="*50)
    print(f"WHISPER (ORIGINAL):   {text_orig}")
    print(f"WHISPER (REMEDIATED): {text_rem}")
    print("="*50)
    print(f"Normalized Edit Distance: {change_score:.4f}")
    
    if change_score < 0.15:
        print("✅ SUCCESS: Meaning preserved.")
    else:
        print("❌ WARNING: Core words were likely deleted.")

if __name__ == "__main__":
    run_silver_standard_eval("clips/FluencyBank_010_0.wav", "outputs/remediated_phase2.wav")