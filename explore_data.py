from datasets import load_dataset,concatenate_datasets
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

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

baseline= DummyClassifier(strategy="most_frequent")
baseline.fit(X_train_tfidf,y_train)
baseline_predicitons = baseline.predict(X_test_tfidf)
print("Baseline Accuracy:",accuracy_score(y_test,baseline_predicitons))


model= LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf,y_train)
print("Classes:", model.classes_)
print("Weights shape:",model.coef_.shape)
print("Intercept shape:",model.intercept_.shape)

new_article = [
    "The Indian cricket team won the championship "
    "after an outstanding performance in the final match."
]

new_article_tfidf= tfidf.transform(new_article)
print(new_article_tfidf.shape)

prediction = model.predict(new_article_tfidf)

print("Predicted category:", prediction[0])
probabilities = model.predict_proba(new_article_tfidf)

print(model.classes_)
print(probabilities.round(3))

pipeline =Pipeline([
    ("tfidf",TfidfVectorizer()),
    ("classifier",LogisticRegression(max_iter=1000))
])

pipeline.fit(X_train,y_train)
new_article = [
    "The Indian cricket team won the championship."
]

prediction= pipeline.predict(new_article)
print("Predicted Category:",prediction[0])
test_predictions =pipeline.predict(X_test)

print(test_predictions[:10])
print("Total predicitons:", len(test_predictions))

model_accuracy= accuracy_score(y_test,test_predictions)
print("Model accuracy :",model_accuracy)

baseline_accuracy= accuracy_score(y_test,baseline_predicitons)
print("Baseline accuracy:", baseline_accuracy * 100, "%")
print("Model accuracy:", model_accuracy * 100, "%")

#count of unequal predictions
cntintcorrect=0
cntcorrect=0
for actual,predicted in zip(y_test,test_predictions):
    if actual!=predicted:
        cntintcorrect+=1
    else:
        cntcorrect+=1

print("incorrect predicitions",cntintcorrect)
print("correct predicitions",cntcorrect)
print("total predictions:",cntintcorrect+cntcorrect)

print(classification_report(y_test, test_predictions))

macro_f1=f1_score(y_test,test_predictions,average="macro")
weighted_f1 = f1_score(y_test, test_predictions, average="weighted")

print("Macro F1:", macro_f1)
print("Weighted F1:", weighted_f1)
categories=pipeline.classes_

cm= confusion_matrix(
    y_test,
    test_predictions,
    labels=categories
)

print("categories",categories)
print("Confusion matrix")
print(cm)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=categories,
    yticklabels=categories
)

plt.xlabel("Predicted category")
plt.ylabel("Actual category")
plt.title("News Classifier - Confusion Matrix")

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

results = pd.DataFrame({
    "article": X_test,
    "actual": y_test,
    "predicted": test_predictions
})

print(results.head())

wrong_predictions = results[
    results["actual"] != results["predicted"]
]

print(wrong_predictions)
print("Total errors:", len(wrong_predictions))

print(wrong_predictions["actual"].value_counts())

wrong_probabilities= pipeline.predict_proba(wrong_predictions["article"])
print(wrong_probabilities.round(3))
print(wrong_probabilities.shape)

print(pipeline.classes_)




for i in range(0,len(wrong_predictions)):
    print("Actual:",wrong_predictions.iloc[i]["actual"])
    print("Predicted:",wrong_predictions.iloc[i]["predicted"])
    print("Article",wrong_predictions.iloc[i]["article"][:300])
    print("Probabilities",wrong_probabilities[i].round(3))
    print(" ")


