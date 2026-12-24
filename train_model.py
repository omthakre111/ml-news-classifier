from datasets import load_dataset,concatenate_datasets
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

dataset=load_dataset("SetFit/bbc-news")

combined_dataset=concatenate_datasets([
    dataset["train"],
    dataset["test"]
])

df=combined_dataset.to_pandas()

label_counts=df.groupby("text")["label_text"].nunique()
#print("conflicting labels",(label_counts>1).sum())

df=df.drop_duplicates(subset=["text"])
df = df.reset_index(drop=True)

X=df["text"]
y=df["label_text"]

X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

baseline=DummyClassifier(strategy="most_frequent")
baseline.fit(X_train,y_train)
baseline_predicitons=baseline.predict(X_test)
print("baseline accuracy: ",accuracy_score(y_test,baseline_predicitons))

pipeline=Pipeline([
    ("tfidf" ,TfidfVectorizer()),
    ("classifier" ,LogisticRegression(max_iter=1000))

])

pipeline.fit(X_train,y_train)
predicitons=pipeline.predict(X_test)

print("Model accuracy:",accuracy_score(y_test,predicitons))
print(classification_report(y_test,predicitons))

joblib.dump(pipeline,"news_model.joblib")







