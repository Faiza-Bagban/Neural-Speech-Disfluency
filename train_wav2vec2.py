# import torch
# from torch.utils.data import DataLoader
# from src.dataset import SpeechDataset
# from src.model_wav2vec2 import load_model
# from src.train_utils import train_one_epoch

# def main():
#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     # TODO: Replace with SEP-28k file loading
#     files = ["data/raw/test/sample.wav"]
#     labels = [0]

#     dataset = SpeechDataset(files, labels)
#     loader = DataLoader(dataset, batch_size=4, shuffle=True)

#     model = load_model(num_labels=2).to(device)

#     optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

#     for epoch in range(5):
#         loss = train_one_epoch(model, loader, optimizer, device)
#         print(f"Epoch {epoch}: Loss = {loss}")

#     torch.save(model.state_dict(), "outputs/checkpoints/wav2vec2.pt")

# if __name__ == "__main__":
#     main()







# import os
# import torch
# from torch.utils.data import DataLoader

# from src.dataset import SpeechDataset
# from src.model_wav2vec2 import load_model
# from src.train_utils import train_one_epoch


# def main():
#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     print("Using device:", device)

#     # ---- Dataset ----
#     dataset = SpeechDataset(
#         csv_path="data/SEP-28k_labels.csv",
#         clips_dir="clips",
#         sr=16000,
#         max_duration=5
#     )

#     loader = DataLoader(
#     dataset,
#     batch_size=6,
#     shuffle=True,
#     num_workers=2,
#     pin_memory=True
# )


#     # ---- Model ----
#     model = load_model(num_labels=2).to(device)

#     optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

#     # ---- Training Loop ----
#     for epoch in range(5):
#         loss = train_one_epoch(model, loader, optimizer, device)
#         print(f"Epoch {epoch}: Loss = {loss}")

#     # ---- Save Model ----
#     os.makedirs("outputs/checkpoints", exist_ok=True)
#     torch.save(model.state_dict(), "outputs/checkpoints/wav2vec2.pt")


# if __name__ == "__main__":
#     main()




import os
import torch
from torch.utils.data import DataLoader, random_split

from src.dataset import SpeechDataset
from src.model_wav2vec2 import load_model
from src.train_utils import train_one_epoch


def evaluate(model, dataloader, device):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for audio, labels in dataloader:
            audio = audio.to(device)
            labels = labels.to(device)

            outputs = model(audio, labels=labels)
            loss = outputs.loss
            logits = outputs.logits

            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total

    return avg_loss, accuracy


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

    # -------- Train / Validation split --------
    val_size = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=6,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=6,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    # -------- Model --------
    model = load_model(num_labels=2).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    os.makedirs("outputs/checkpoints", exist_ok=True)

    best_acc = 0

    # -------- Training Loop --------
    for epoch in range(5):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device
        )

        val_loss, val_acc = evaluate(
            model, val_loader, device
        )

        print(f"\nEpoch {epoch}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_acc:.4f}")

        # save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                model.state_dict(),
                "outputs/checkpoints/best_model.pt"
            )
            print("Best model saved!")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
