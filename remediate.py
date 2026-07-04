# # import whisper
# # from text_cleaner import clean_text


# # def main():
# #     print("Loading Whisper model...")
# #     model = whisper.load_model("base")

# #     audio_path = input("Enter audio file path: ")

# #     print("\nTranscribing...")
# #     result = model.transcribe(audio_path)

# #     raw_text = result["text"]

# #     print("\nOriginal text:")
# #     print(raw_text)

# #     corrected_text = clean_text(raw_text)

# #     print("\nCorrected fluent text:")
# #     print(corrected_text)


# # if __name__ == "__main__":
# #     main()




# # import torch
# # import torchaudio
# # import numpy as np
# # from src.model_wav2vec2 import load_model
# # import os

# # DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# # def get_remediated_audio(input_path, model, window_sec=3.0, stride_sec=1.5):
# #     """
# #     Slices long audio, keeps fluent parts, and stitches them.
# #     """
# #     waveform, sr = torchaudio.load(input_path)
# #     if sr != 16000:
# #         waveform = torchaudio.functional.resample(waveform, sr, 16000)
    
# #     waveform = waveform.mean(dim=0) # Mono
# #     window_size = int(window_sec * 16000)
# #     stride_size = int(stride_sec * 16000)
    
# #     fluent_segments = []
    
# #     # Sliding window loop
# #     for start in range(0, len(waveform) - window_size, stride_size):
# #         chunk = waveform[start : start + window_size]
        
# #         # Prepare for model (Batch size 1)
# #         input_tensor = chunk.unsqueeze(0).to(DEVICE)
        
# #         with torch.no_grad():
# #             logits = model(input_tensor).logits
# #             probs = torch.softmax(logits, dim=1)
# #             # Use a confidence threshold because of the 99% recall / over-flagging
# #             # is_disfluent = probs[0][1].item() > 0.85 
# #             is_disfluent = probs[0][1].item() > 0.98
            
# #         if not is_disfluent:
# #             fluent_segments.append(chunk)

# #     if not fluent_segments:
# #         return None

# #     # Concatenate segments (Simplified - no crossfade yet)
# #     remediated_audio = torch.cat(fluent_segments)
# #     return remediated_audio

# # def main():
# #     model = load_model(num_labels=2).to(DEVICE)
# #     model.load_state_dict(torch.load("outputs/checkpoints/best_model.pt"))
# #     model.eval()

# #     input_file = "clips/FluencyBank_010_0.wav"

# #     print(f"Current Working Directory: {os.getcwd()}")
# #     print(f"Checking for file at: {os.path.abspath(input_file)}")
# #     print(f"Does it exist? {os.path.exists(input_file)}")

# #     if not os.path.exists(input_file):
# #         print("❌ ERROR: File not found! Check the spelling or path.")
# #         return
# #     # Test on a specific file from your list
# #     # output = get_remediated_audio("clips/sample.wav", model)
# #     output = get_remediated_audio("clips/FluencyBank_010_0.wav", model)

# #     if output is not None:
# #         torchaudio.save("outputs/corrected_speech.wav", output.unsqueeze(0), 16000)
# #         print("Phase 2: Remediation complete. Saved to outputs/corrected_speech.wav")

# # if __name__ == "__main__":
# #     main()




# import torch
# import torchaudio
# import numpy as np
# import os
# from src.model_wav2vec2 import load_model

# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# def apply_crossfade(segments, fade_len=1600):
#     """
#     Stitches audio segments with a 100ms linear crossfade to eliminate pops/clicks.
#     """
#     if not segments:
#         return None
#     if len(segments) == 1:
#         return segments[0]

#     reconstructed = segments[0].clone()
    
#     for i in range(1, len(segments)):
#         next_seg = segments[i].clone()
        
#         # Ensure segments are long enough for the fade
#         if len(reconstructed) < fade_len or len(next_seg) < fade_len:
#             reconstructed = torch.cat([reconstructed, next_seg])
#             continue

#         # Create linear fade tensors
#         fade_out = torch.linspace(1.0, 0.0, fade_len)
#         fade_in = torch.linspace(0.0, 1.0, fade_len)

#         # Apply fades to the overlapping region
#         reconstructed[-fade_len:] = reconstructed[-fade_len:] * fade_out
#         next_seg[:fade_len] = next_seg[:fade_len] * fade_in

#         # Combine: keep the main body of 'reconstructed', 
#         # add the overlapping faded region, then add the rest of 'next_seg'
#         overlap = reconstructed[-fade_len:] + next_seg[:fade_len]
#         reconstructed = torch.cat([reconstructed[:-fade_len], overlap, next_seg[fade_len:]])

#     return reconstructed

# # def get_remediated_audio(input_path, model, window_sec=3.0, stride_sec=1.0):
# #     """
# #     Processes audio using a sliding window and filters out disfluent segments.
# #     """
# #     waveform, sr = torchaudio.load(input_path)
# #     if sr != 16000:
# #         waveform = torchaudio.functional.resample(waveform, sr, 16000)
    
# #     waveform = waveform.mean(dim=0) # Convert to Mono
# #     window_size = int(window_sec * 16000)
# #     stride_size = int(stride_sec * 16000)
    
# #     fluent_segments = []
    
# #     # Sliding window loop
# #     for start in range(0, len(waveform) - window_size, stride_size):
# #         chunk = waveform[start : start + window_size]
# #         input_tensor = chunk.unsqueeze(0).to(DEVICE)
        
# #         with torch.no_grad():
# #             logits = model(input_tensor).logits
# #             probs = torch.softmax(logits, dim=1)
            
# #             # HIGH THRESHOLD: We only cut if the model is >98% sure it's disfluent.
# #             # This compensates for the 65% Fluent Recall (protects good speech).
# #             is_disfluent = probs[0][1].item() > 0.98
            
# #         if not is_disfluent:
# #             fluent_segments.append(chunk)

# #     # Use the crossfade utility for smoother audio
# #     return apply_crossfade(fluent_segments)


# def get_remediated_audio(input_path, model, window_sec=1.0, stride_sec=0.5): # Smaller windows
#     waveform, sr = torchaudio.load(input_path)
#     if sr != 16000:
#         waveform = torchaudio.functional.resample(waveform, sr, 16000)
    
#     waveform = waveform.mean(dim=0)
#     window_size = int(window_sec * 16000)
#     stride_size = int(stride_sec * 16000)
    
#     fluent_segments = []
    
#     # Iterate through chunks
#     for start in range(0, len(waveform) - window_size, stride_size):
#         chunk = waveform[start : start + window_size]
#         input_tensor = chunk.unsqueeze(0).to(DEVICE)
        
#         with torch.no_grad():
#             logits = model(input_tensor).logits
#             probs = torch.softmax(logits, dim=1)
#             # Try a more moderate threshold first
#             is_disfluent = probs[0][1].item() > 0.85 
            
#         if not is_disfluent:
#             fluent_segments.append(chunk)

#     # FALLBACK: If nothing is fluent, return original instead of None
#     if not fluent_segments:
#         print("⚠ All segments flagged as disfluent. Returning original audio.")
#         return waveform

#     return apply_crossfade(fluent_segments)

# def main():
#     print(f"--- Phase 2: Speech Remediation (Device: {DEVICE}) ---")
    
#     # Load model using your custom source logic
#     model = load_model(num_labels=2).to(DEVICE)
#     model.load_state_dict(torch.load("outputs/checkpoints/best_model.pt", weights_only=False))
#     model.eval()

#     # Define the input file (Relative path, no leading slash)
#     input_file = os.path.join("clips", "FluencyBank_010_0.wav")

#     if not os.path.exists(input_file):
#         print(f"❌ ERROR: File not found at {os.path.abspath(input_file)}")
#         return

#     print(f"Processing: {input_file}...")
#     output = get_remediated_audio(input_file, model)

#     if output is not None:
#         os.makedirs("outputs", exist_ok=True)
#         save_path = "outputs/remediated_phase2.wav"
#         torchaudio.save(save_path, output.unsqueeze(0), 16000)
#         print(f"✅ Success! Remediated audio saved to: {save_path}")
#     else:
#         print("⚠ Warning: No fluent segments were found. Try lowering the threshold.")

# if __name__ == "__main__":
#     main()



# Gemini

# import torch
# import torchaudio
# import numpy as np
# import os
# from src.model_wav2vec2 import load_model

# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# def apply_crossfade(segments, fade_len=1600):
#     """
#     Stitches audio segments with a 100ms linear crossfade to eliminate pops/clicks.
#     """
#     if not segments:
#         return None
#     if len(segments) == 1:
#         return segments[0]

#     reconstructed = segments[0].clone()
    
#     for i in range(1, len(segments)):
#         next_seg = segments[i].clone()
        
#         if len(reconstructed) < fade_len or len(next_seg) < fade_len:
#             reconstructed = torch.cat([reconstructed, next_seg])
#             continue

#         fade_out = torch.linspace(1.0, 0.0, fade_len)
#         fade_in = torch.linspace(0.0, 1.0, fade_len)

#         reconstructed[-fade_len:] = reconstructed[-fade_len:] * fade_out
#         next_seg[:fade_len] = next_seg[:fade_len] * fade_in

#         overlap = reconstructed[-fade_len:] + next_seg[:fade_len]
#         reconstructed = torch.cat([reconstructed[:-fade_len], overlap, next_seg[fade_len:]])

#     return reconstructed



# def get_remediated_audio(input_path, model, window_sec=0.5, stride_sec=0.1): 
#     waveform, sr = torchaudio.load(input_path)
#     if sr != 16000: waveform = torchaudio.functional.resample(waveform, sr, 16000)
#     waveform = waveform.mean(dim=0)
    
#     window_size, stride_size = int(window_sec * 16000), int(stride_sec * 16000)
    
#     probs = []
#     for start in range(0, len(waveform) - window_size, stride_size):
#         chunk = waveform[start : start + window_size].unsqueeze(0).to(DEVICE)
#         with torch.no_grad():
#             probs.append(torch.softmax(model(chunk).logits, dim=1)[0][1].item())

#     # CALIBRATION: Based on your plot, 0.93 is the 'Danger Zone'
#     # We only cut if the probability is in the top 5% of the spikes seen in the plot
#     keep_mask = torch.ones_like(waveform, dtype=torch.bool)
    
#     for i in range(1, len(probs) - 1):
#         # We look for the peaks near 0.95 shown in your diagnostic image
#         if probs[i] > 0.93: 
#             start_sample = i * stride_size
#             end_sample = start_sample + stride_size
#             keep_mask[start_sample:end_sample] = False

#     remediated = waveform[keep_mask]
    
#     # Safety check to prevent returning empty audio
#     return remediated if len(remediated) > 1600 else waveform



import torch
import torchaudio
import numpy as np
import os
from src.model_wav2vec2 import load_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def get_remediated_audio(input_path, model, window_sec=0.5, stride_sec=0.1): 
    """
    Calibrated remediation using Sample-Level Masking to prevent acoustic artifacts.
    """
    waveform, sr = torchaudio.load(input_path)
    if sr != 16000: 
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
    waveform = waveform.mean(dim=0)
    
    window_size, stride_size = int(window_sec * 16000), int(stride_sec * 16000)
    
    probs = []
    # Step 1: Scan for disfluency probabilities
    for start in range(0, len(waveform) - window_size, stride_size):
        chunk = waveform[start : start + window_size].unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model(chunk).logits
            probs.append(torch.softmax(logits, dim=1)[0][1].item())

    # Step 2: Sample-Level Masking
    # We use 0.93 based on the peaks identified in your diagnostic plot.
    keep_mask = torch.ones_like(waveform, dtype=torch.bool)
    
    for i in range(len(probs)):
        if probs[i] > 0.93: 
            start_sample = i * stride_size
            end_sample = start_sample + stride_size
            # Only mask if within bounds
            if end_sample <= len(waveform):
                keep_mask[start_sample:end_sample] = False

    # Step 3: Reconstruction
    remediated = waveform[keep_mask]
    
    # Fallback: if over-editing occurs (empty result), return original
    if len(remediated) < 1600:
        print("⚠ Over-editing detected. Returning original signal.")
        return waveform

    return remediated

def main():
    print(f"--- Phase 2: Calibrated Remediation (Threshold: 0.93) ---")
    
    # Load Model
    model = load_model(num_labels=2).to(DEVICE)
    model.load_state_dict(torch.load("outputs/checkpoints/best_model.pt", weights_only=False))
    model.eval()

    # Input File Path
    input_file = os.path.join("clips", "FluencyBank_010_0.wav")

    if not os.path.exists(input_file):
        print(f"❌ ERROR: File not found at {os.path.abspath(input_file)}")
        return

    print(f"Processing: {input_file}...")
    output = get_remediated_audio(input_file, model)

    # Save Result
    os.makedirs("outputs", exist_ok=True)
    save_path = "outputs/remediated_phase2.wav"
    torchaudio.save(save_path, output.unsqueeze(0), 16000)
    print(f"✅ Success! Remediated audio saved to: {save_path}")

if __name__ == "__main__":
    main()