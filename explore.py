import pandas as pd

df = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "text"],
    quoting=3,  # treat quote marks as normal characters
)

print(df.shape)
print(df["label"].value_counts(normalize=True))

df["length"] = df["text"].str.len()
print(df.groupby("label")["length"].describe())

print(df[df["label"] == "spam"]["text"].sample(10, random_state=1).to_list())