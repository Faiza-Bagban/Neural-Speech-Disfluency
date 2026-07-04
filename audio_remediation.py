import torch
import torchaudio

from src.model_wav2vec2 import load_model


def split_audio(audio, chunk_size):
    chunks = []
    length = audio.shape[0]

    for start in range(0, length, chunk_size):
        end = start + chunk_size
        chunk = audio[start:end]

        if len(chunk) < chunk_size:
            pad = chunk_size - len(chunk)
            chunk = torch.nn.functional.pad(chunk, (0, pad))

        chunks.append(chunk)

    return chunks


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

    waveform, sr = torchaudio.load(audio_path)

    if sr != 16000:
        waveform = torchaudio.functional.resample(
            waveform, sr, 16000
        )

    audio = waveform.mean(dim=0)

    chunk_duration = 0.5  # seconds
    chunk_size = int(16000 * chunk_duration)

    chunks = split_audio(audio, chunk_size)

    # fluent_chunks = []

    # print("\nProcessing chunks...")

    # with torch.no_grad():
    #     for chunk in chunks:
    #         inp = chunk.unsqueeze(0).to(device)
    #         outputs = model(inp)
    #         # pred = torch.argmax(outputs.logits, dim=1).item()

    #         # if pred == 0:  # fluent
    #         #     fluent_chunks.append(chunk)

    #         probs = torch.softmax(outputs.logits, dim=1)
    #         fluent_prob = probs[0][0].item()

    #         # keep chunk if reasonably fluent
    #         if fluent_prob > 0.4:
    #             fluent_chunks.append(chunk)



    fluent_chunks = []

    threshold = 0.01  # energy threshold

    for chunk in chunks:
        energy = torch.mean(chunk.abs())

        if energy > threshold:
            fluent_chunks.append(chunk)

    if len(fluent_chunks) == 0:
        print("No fluent speech detected.")
        return

    corrected_audio = torch.cat(fluent_chunks)

    torchaudio.save(
        "corrected_output.wav",
        corrected_audio.unsqueeze(0),
        16000
    )

    print("\nCorrected audio saved as corrected_output.wav")


if __name__ == "__main__":
    main()
