import torch
import numpy as np
from torch.utils.data import DataLoader
from src.dataset import SpeechDataset
from src.model_wav2vec2 import load_model
from tqdm import tqdm
import os


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():

    os.makedirs("outputs", exist_ok=True)

    # ---- Load dataset (same CSV you used for training) ----
    dataset = SpeechDataset(
        csv_path="data/SEP-28k_labels.csv",
        clips_dir="clips"
    )

    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    # ---- Load trained model ----
    model = load_model(num_labels=2).to(DEVICE)
    model.load_state_dict(torch.load("outputs/checkpoints/best_model.pt"))
    model.eval()

    y_true = []
    y_pred = []
    y_probs = []
    file_paths = []

    with torch.no_grad():
        for audio, labels, paths in tqdm(loader):
            audio = audio.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(audio).logits
            probs = torch.softmax(logits, dim=1)

            preds = torch.argmax(probs, dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_probs.extend(probs.cpu().numpy())
            file_paths.extend(paths)

    np.save("outputs/y_true.npy", np.array(y_true))
    np.save("outputs/y_pred.npy", np.array(y_pred))
    np.save("outputs/y_probs.npy", np.array(y_probs))
    np.save("outputs/file_paths.npy", np.array(file_paths))

    print("\nSaved Phase-1 prediction files into outputs/")


if __name__ == "__main__":
    main()
