# import os
# import torch
# import librosa

# class SpeechDataset(torch.utils.data.Dataset):
#     def __init__(self, file_list, labels, sr=16000, max_duration=10):
#         self.file_list = file_list
#         self.labels = labels
#         self.sr = sr
#         self.max_len = int(sr * max_duration)

#     def __len__(self):
#         return len(self.file_list)

#     def __getitem__(self, idx):
#         audio, _ = librosa.load(self.file_list[idx], sr=self.sr)

#         if len(audio) > self.max_len:
#             audio = audio[:self.max_len]
#         else:
#             pad = self.max_len - len(audio)
#             audio = torch.nn.functional.pad(torch.tensor(audio), (0, pad))

#         return audio, self.labels[idx]





# import os
# import torch
# import librosa
# import pandas as pd


# class SpeechDataset(torch.utils.data.Dataset):
#     def __init__(self, csv_path, clips_dir, sr=16000, max_duration=8):
#         self.df = pd.read_csv(csv_path)
#         self.clips_dir = clips_dir
#         self.sr = sr
#         self.max_len = int(sr * max_duration)

#         # Adjust column names if needed
#         self.file_names = self.df["clip_name"].values
#         self.labels = self.df["label"].values

#     def __len__(self):
#         return len(self.file_names)

#     def __getitem__(self, idx):
#         file_path = os.path.join(self.clips_dir, self.file_names[idx])

#         audio, _ = librosa.load(file_path, sr=self.sr)

#         if len(audio) > self.max_len:
#             audio = audio[:self.max_len]
#         else:
#             pad = self.max_len - len(audio)
#             audio = torch.nn.functional.pad(torch.tensor(audio), (0, pad))

#         return audio, torch.tensor(self.labels[idx]).long()




# import os
# import torch
# import librosa
# import pandas as pd


# class SpeechDataset(torch.utils.data.Dataset):
#     def __init__(self, csv_path, clips_dir, sr=16000, max_duration=5):
#         self.df = pd.read_csv(csv_path)

# # use subset for faster training
#         self.df = self.df.sample(6000, random_state=42)

#         self.clips_dir = clips_dir
#         self.sr = sr
#         self.max_len = int(sr * max_duration)


#         # ---- build filename ----
#         self.file_names = (
#             self.df["Show"].astype(str)
#             + "_"
#             + self.df["EpId"].astype(str)
#             + "_"
#             + self.df["ClipId"].astype(str)
#             + ".wav"
#         ).values

#         # ---- binary label ----
#         stutter_cols = [
#             "Prolongation",
#             "Block",
#             "SoundRep",
#             "WordRep",
#             "Interjection"
#         ]

#         self.labels = (
#             self.df[stutter_cols].sum(axis=1) > 0
#         ).astype(int).values

#     def __len__(self):
#         return len(self.file_names)

#     def __getitem__(self, idx):
#         file_path = os.path.join(self.clips_dir, self.file_names[idx])

#         audio, _ = librosa.load(file_path, sr=self.sr)
#         audio = torch.tensor(audio)

#         if len(audio) > self.max_len:
#             audio = audio[:self.max_len]
#         else:
#             pad = self.max_len - len(audio)
#             audio = torch.nn.functional.pad(audio, (0, pad))

#         label = torch.tensor(self.labels[idx]).long()

#         return audio, label






import os
import torch
import torchaudio
import pandas as pd


class SpeechDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path, clips_dir, sr=16000, max_duration=5):
        self.df = pd.read_csv(csv_path)

        # ---- use subset for faster training ----
        self.df = self.df.sample(6000, random_state=42)

        self.clips_dir = clips_dir
        self.sr = sr
        self.max_len = int(sr * max_duration)

        # ---- build filename ----
        self.file_names = (
            self.df["Show"].astype(str)
            + "_"
            + self.df["EpId"].astype(str)
            + "_"
            + self.df["ClipId"].astype(str)
            + ".wav"
        ).values

        # ---- binary label ----
        stutter_cols = [
            "Prolongation",
            "Block",
            "SoundRep",
            "WordRep",
            "Interjection"
        ]

        self.labels = (
            self.df[stutter_cols].sum(axis=1) > 0
        ).astype(int).values

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        file_path = os.path.join(self.clips_dir, self.file_names[idx])

        # ---- fast audio loading ----
        waveform, sr = torchaudio.load(file_path)

        # resample if needed
        if sr != self.sr:
            waveform = torchaudio.functional.resample(
                waveform, sr, self.sr
            )

        # convert to mono
        audio = waveform.mean(dim=0)

        # pad or trim
        if len(audio) > self.max_len:
            audio = audio[:self.max_len]
        else:
            pad = self.max_len - len(audio)
            audio = torch.nn.functional.pad(audio, (0, pad))

        label = torch.tensor(self.labels[idx]).long()

        return audio, label,file_path
