from datasets import load_dataset,concatenate_datasets
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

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

tfidf=TfidfVectorizer()
X_train_tfidf=tfidf.fit_transform(X_train)
X_test_tfidf=tfidf.transform(X_test)

print("Training matrix:", X_train_tfidf.shape)
print("Testing matrix:", X_test_tfidf.shape)

print("Vocabulary size :", len(tfidf.get_feature_names_out()) )

words=tfidf.get_feature_names_out()
print("First 30 words",words[:30])

rows,coloumns=X_train_tfidf.shape
total_elements=rows*coloumns
sparsity=1-(X_train_tfidf.nnz/total_elements)
print(words[10000:10030])
print("Sparsity :",sparsity *100, "%")