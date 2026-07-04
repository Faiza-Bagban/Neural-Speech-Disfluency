import torch
import torchaudio
import matplotlib.pyplot as plt
from src.model_wav2vec2 import load_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def plot_stutter_map(path):
    model = load_model(num_labels=2).to(DEVICE)
    model.load_state_dict(torch.load("outputs/checkpoints/best_model.pt", weights_only=False))
    model.eval()

    waveform, sr = torchaudio.load(path)
    if sr != 16000: waveform = torchaudio.functional.resample(waveform, sr, 16000)
    waveform = waveform.mean(dim=0)

    # Window parameters
    window_size = int(0.5 * 16000)
    stride = int(0.1 * 16000)
    
    probs_list = []
    times = []

    for start in range(0, len(waveform) - window_size, stride):
        chunk = waveform[start : start + window_size].unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            p = torch.softmax(model(chunk).logits, dim=1)[0][1].item()
            probs_list.append(p)
            times.append(start / 16000)

    # Visualization
    plt.figure(figsize=(12, 4))
    plt.plot(times, probs_list, color='red', label='Disfluency Probability')
    plt.axhline(y=0.99, color='black', linestyle='--', label='Current Cut Threshold')
    plt.fill_between(times, 0, probs_list, color='red', alpha=0.2)
    plt.title(f"Stutter Probability Map: {path}")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Probability")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    plot_stutter_map("clips/FluencyBank_010_0.wav")