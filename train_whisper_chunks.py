import os
import torch
import torchaudio
import pandas as pd
import whisper
from torch import nn
from torch.utils.data import Dataset, DataLoader


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SR = 16000
CHUNK_SEC = 0.5
CHUNK_SIZE = int(SR * CHUNK_SEC)


# ---------------- Dataset ---------------- #

class WhisperChunkDataset(Dataset):
    def __init__(self, csv_path, clips_dir, max_files=2000):
        self.df = pd.read_csv(csv_path)

        stutter_cols = ["Prolongation", "Block", "SoundRep", "WordRep", "Interjection"]
        self.df["label"] = (self.df[stutter_cols].sum(axis=1) > 0).astype(int)

        self.df = self.df.sample(max_files, random_state=42)

        self.files = (
            self.df["Show"].astype(str)
            + "_"
            + self.df["EpId"].astype(str)
            + "_"
            + self.df["ClipId"].astype(str)
            + ".wav"
        ).values

        self.labels = self.df["label"].values
        self.clips_dir = clips_dir

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = os.path.join(self.clips_dir, self.files[idx])

        audio, sr = torchaudio.load(path)
        if sr != SR:
            audio = torchaudio.functional.resample(audio, sr, SR)

        audio = audio.mean(dim=0)

        if len(audio) < CHUNK_SIZE:
            audio = torch.nn.functional.pad(audio, (0, CHUNK_SIZE - len(audio)))

        start = torch.randint(0, max(1, len(audio) - CHUNK_SIZE), (1,)).item()
        chunk = audio[start:start + CHUNK_SIZE]

        return chunk, torch.tensor(self.labels[idx]).long()


# ---------------- Model ---------------- #

class WhisperClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.whisper = whisper.load_model("base").encoder
        for p in self.whisper.parameters():
            p.requires_grad = False

        self.head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 2)
        )

    # def forward(self, audio):
    #     mel = whisper.log_mel_spectrogram(audio, padding=whisper.audio.N_SAMPLES)

    #     with torch.no_grad():
    #         feat = self.whisper(mel)

    #     pooled = feat.mean(dim=1)
    #     return self.head(pooled)

    def forward(self, audio):
        # Pad waveform to 30 seconds for Whisper
        target_len = whisper.audio.N_SAMPLES

        if audio.shape[1] < target_len:
            pad = target_len - audio.shape[1]
            audio = torch.nn.functional.pad(audio, (0, pad))

        # Convert to mel
        mel = whisper.log_mel_spectrogram(audio)

        with torch.no_grad():
            feat = self.whisper(mel)

        pooled = feat.mean(dim=1)
        return self.head(pooled)



# ---------------- Train ---------------- #

def main():
    print("Using device:", DEVICE)

    dataset = WhisperChunkDataset(
        csv_path="data/SEP-28k_labels.csv",
        clips_dir="clips",
        max_files=3000
    )

    loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=2)

    model = WhisperClassifier().to(DEVICE)
    opt = torch.optim.Adam(model.head.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    os.makedirs("outputs/whisper_chunks", exist_ok=True)

    for epoch in range(6):
        total = 0

        for audio, labels in loader:
            audio = audio.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(audio)
            loss = loss_fn(logits, labels)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total += loss.item()

        print(f"Epoch {epoch} Loss: {total / len(loader):.4f}")

    torch.save(model.state_dict(), "outputs/whisper_chunks/chunk_model.pt")
    print("\nSaved model → outputs/whisper_chunks/chunk_model.pt")


if __name__ == "__main__":
    main()
