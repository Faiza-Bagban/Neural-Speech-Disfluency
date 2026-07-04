import pandas as pd

df = pd.read_csv("data/SEP-28k_labels.csv")

stutter_cols = [
    "Prolongation",
    "Block",
    "SoundRep",
    "WordRep",
    "Interjection"
]

df["disfluency_count"] = df[stutter_cols].sum(axis=1)

# choose stronger disfluency
df = df[df["disfluency_count"] >= 2]


files = (
    df["Show"].astype(str)
    + "_"
    + df["EpId"].astype(str)
    + "_"
    + df["ClipId"].astype(str)
    + ".wav"
)

print("\nSample disfluent clips:\n")

for f in files.head(20):
    print("clips\\" + f)
