import os
import torch
import torchaudio
import pandas as pd
from tqdm import tqdm
import whisper
from jiwer import wer
import re

# Import your existing model loading and remediation logic
from src.model_wav2vec2 import load_model
# Assuming remediate.py is in the same folder, we'll redefine the function 
# locally to ensure the 0.93 threshold is used correctly.

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def normalize_text(text):
    """Clean text for fair WER calculation."""
    text = text.lower()
    return re.sub(r'[^\w\s]', '', text).strip()

def get_remediated_audio_calibrated(input_path, model, threshold=0.93):
    """Surgical remediation with the calibrated 0.93 threshold."""
    waveform, sr = torchaudio.load(input_path)
    if sr != 16000: waveform = torchaudio.functional.resample(waveform, sr, 16000)
    waveform = waveform.mean(dim=0)
    
    window_size, stride_size = int(0.5 * 16000), int(0.1 * 16000)
    probs = []
    
    with torch.no_grad():
        for start in range(0, len(waveform) - window_size, stride_size):
            chunk = waveform[start : start + window_size].unsqueeze(0).to(DEVICE)
            probs.append(torch.softmax(model(chunk).logits, dim=1)[0][1].item())

    keep_mask = torch.ones_like(waveform, dtype=torch.bool)
    for i in range(len(probs)):
        if probs[i] > threshold:
            start_samp = i * stride_size
            end_samp = start_samp + stride_size
            if end_samp <= len(waveform):
                keep_mask[start_samp:end_samp] = False

    remediated = waveform[keep_mask]
    return remediated if len(remediated) > 1600 else waveform

def main():
    # 1. Setup Folders and Paths
    report_path = "outputs/reports/batch_results.csv"
    output_dir = "outputs/batch_remediated"
    os.makedirs("outputs/reports", exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # 2. Resume Logic: Check which files are already done
    processed_files = set()
    if os.path.exists(report_path):
        existing_df = pd.read_csv(report_path)
        processed_files = set(existing_df['file'].astype(str).tolist())
        print(f"⏩ Resuming: {len(processed_files)} files already processed.")

    # 3. Load Models (Load once to save VRAM)
    print("--- Loading Models into VRAM ---")
    w2v_model = load_model(num_labels=2).to(DEVICE)
    w2v_model.load_state_dict(torch.load("outputs/checkpoints/best_model.pt", weights_only=False))
    w2v_model.eval()
    
    whisper_model = whisper.load_model("base").to(DEVICE)

    # 4. Get File List
    input_dir = "clips"
    all_files = [f for f in os.listdir(input_dir) if f.endswith(".wav")]
    files_to_process = [f for f in all_files if f not in processed_files]

    # 5. The Serial Batch Loop
    for fname in tqdm(files_to_process, desc="Processing Batch"):
        try:
            in_path = os.path.join(input_dir, fname)
            out_path = os.path.join(output_dir, f"rem_{fname}")

            # Step A: Remediation
            rem_audio = get_remediated_audio_calibrated(in_path, w2v_model)
            torchaudio.save(out_path, rem_audio.unsqueeze(0), 16000)

            # Step B: Whisper Validation
            with torch.no_grad():
                orig_raw = whisper_model.transcribe(in_path)['text']
                rem_raw = whisper_model.transcribe(out_path)['text']
                
                orig_norm = normalize_text(orig_raw)
                rem_norm = normalize_text(rem_raw)
                edit_dist = wer(orig_norm, rem_norm)

            # Step C: Save Result immediately (Append mode)
            new_row = pd.DataFrame([{
                "file": fname,
                "original_text": orig_norm,
                "remediated_text": rem_norm,
                "edit_dist": edit_dist
            }])
            new_row.to_csv(report_path, mode='a', header=not os.path.exists(report_path), index=False)

            # Step D: Clear GPU cache to prevent memory creep
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"❌ Error on {fname}: {e}")
            continue

    print(f"\n✅ Batch complete! Results in {report_path}")

if __name__ == "__main__":
    main()