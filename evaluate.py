import torch
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import classification_report, confusion_matrix

from src.dataset import SpeechDataset
from src.model_wav2vec2 import load_model


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # -------- Dataset --------
    dataset = SpeechDataset(
        csv_path="data/SEP-28k_labels.csv",
        clips_dir="clips",
        sr=16000,
        max_duration=5
    )

    val_size = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size

    _, val_dataset = random_split(dataset, [train_size, val_size])

    val_loader = DataLoader(
        val_dataset,
        batch_size=6,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    # -------- Load model --------
    model = load_model(num_labels=2)
    model.load_state_dict(
        torch.load("outputs/checkpoints/best_model.pt")
    )
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for audio, labels in val_loader:
            audio = audio.to(device)
            labels = labels.to(device)

            outputs = model(audio)
            preds = torch.argmax(outputs.logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\nClassification Report:\n")
    print(classification_report(all_labels, all_preds))

    print("\nConfusion Matrix:\n")
    print(confusion_matrix(all_labels, all_preds))


if __name__ == "__main__":
    main()
