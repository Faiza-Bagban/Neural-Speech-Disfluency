import os
import torch
import torchaudio

from src.model_wav2vec2 import load_model


def load_audio(path, target_sr=16000, max_duration=5):
    waveform, sr = torchaudio.load(path)

    if sr != target_sr:
        waveform = torchaudio.functional.resample(
            waveform, sr, target_sr
        )

    audio = waveform.mean(dim=0)

    max_len = target_sr * max_duration

    if len(audio) > max_len:
        audio = audio[:max_len]
    else:
        pad = max_len - len(audio)
        audio = torch.nn.functional.pad(audio, (0, pad))

    return audio.unsqueeze(0)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    model = load_model(num_labels=2)
    model.load_state_dict(
        torch.load("outputs/checkpoints/best_model.pt")
    )

    model.to(device)
    model.eval()

    folder = "clips"

    files = sorted(os.listdir(folder))[:500]  # test first 20 clips

    print("\nRunning batch inference...\n")

    with torch.no_grad():
        for fname in files:
            path = os.path.join(folder, fname)

            audio = load_audio(path).to(device)
            outputs = model(audio)
            pred = torch.argmax(outputs.logits, dim=1).item()

            label = "Fluent" if pred == 0 else "Disfluent"
            print(f"{fname} --> {label}")


if __name__ == "__main__":
    main()
