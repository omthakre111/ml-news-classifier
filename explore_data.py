from datasets import load_dataset,concatenate_datasets
from sklearn.model_selection import train_test_split

dataset=load_dataset("SetFit/bbc-news")
print(dataset)

combined_data= concatenate_datasets([
    dataset["train"],
    dataset["test"]
])

df=combined_data.to_pandas()



print(combined_data)
print(df.head())
print(df.shape)
print(df["label_text"].value_counts())

for category in df["label_text"].unique():
    article = df[df["label_text"] == category].iloc[0]

    print("\nCategory:", category)
    print(article["text"][:300])

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate articles:")
print(df["text"].duplicated().sum())
label_counts = df.groupby("text")["label_text"].nunique()

print("Conflicting labels:", (label_counts > 1).sum())


df = df.drop_duplicates(subset=["text"])
df = df.reset_index(drop=True)
X = df["text"]
y = df["label_text"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(df.shape)
print("Training articles:", len(X_train))
print("Testing articles:", len(X_test))

print("\nTraining distribution:")
print(y_train.value_counts(normalize=True))

print("\nTesting distribution:")
print(y_test.value_counts(normalize=True))