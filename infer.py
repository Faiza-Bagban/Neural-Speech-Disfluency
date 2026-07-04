# import torch
# import librosa
# from src.model_wav2vec2 import load_model

# device = "cuda" if torch.cuda.is_available() else "cpu"

# model = load_model(num_labels=2)
# model.load_state_dict(torch.load("outputs/checkpoints/wav2vec2.pt"))
# model.to(device)
# model.eval()

# audio, _ = librosa.load("test.wav", sr=16000)
# audio = torch.tensor(audio).unsqueeze(0).to(device)

# with torch.no_grad():
#     outputs = model(audio)
#     pred = torch.argmax(outputs.logits, dim=1)

# print("Prediction:", pred.item())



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

    audio_path = input("Enter audio file path: ")

    audio = load_audio(audio_path).to(device)

    with torch.no_grad():
        outputs = model(audio)
        pred = torch.argmax(outputs.logits, dim=1).item()

    if pred == 0:
        print("\nPrediction: Fluent speech")
    else:
        print("\nPrediction: Disfluent speech")


if __name__ == "__main__":
    main()
