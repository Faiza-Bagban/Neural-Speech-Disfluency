import torch
from tqdm import tqdm

def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0

    for audio, labels in tqdm(dataloader):
        audio = audio.to(device)
        labels = labels.to(device)

        outputs = model(audio, labels=labels)
        loss = outputs.loss

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.item()

    return total_loss / len(dataloader)
