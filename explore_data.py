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
import joblib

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

#sample articles
sample_articles = [
    "OpenAI released a new generative AI model capable of processing images and text.",

    "The central bank reduced interest rates as inflation slowed.",

    "India won the cricket championship after an impressive batting performance.",

    "The government introduced a new bill in parliament following negotiations with opposition parties.",

    "Netflix announced a new film featuring several award-winning actors."
]

sample_pred=pipeline.predict(sample_articles)
for i in range(0,len(sample_pred)):
    print(sample_articles[i]+"  " +sample_pred[i])

recent_articles = [
    {
        "text": """A major Xbox outage which left some gamers unable to sign in to their Xbox Live account and play digital games has now been resolved.

According to outage tracker Downdetector, thousands of people reported problems with the service from 1030 GMT on Tuesday - particularly with launching games and logging in.

"Sign-in and other online services have now recovered. Thank you for your patience today, and we're sorry for the disruption," said Xbox support said in its latest update on X.

"Any chance you can let us play the games we own offline," one gamer posted after the initial disruption, highlighting how such issues can leave players locked out of digital-only titles like GTA 6.

Xbox's status page previously said there was a major outage in the account and profile section of its services.

"You may not be able to sign-in to your Xbox profile, may be disconnected while signed in, or have other related problems," it said.

"Features that require sign-in like most games, apps and social activity won't be available".

It is unclear what caused the disruption.
""", "expected": "tech"
    },
    {
        "text": """The UK government borrowed less than forecast in November, official figures show.

Net borrowing - the difference between tax receipts and government spending - reached £8.7bn, the Office for National Statistics said, which is lower than the same month last year.

It is better than economists and the Office for Budget Responsibility (OBR) predicted but it is mainly because of a change in the way that the government accounts for student loans. Other data shows the government paid £8.1bn in interest on its debt, a record figure for November.

Meanwhile, UK economic growth between July and September was revised down from 0.7% to 0.6%, mainly because of declining activity in the construction sector.

The OBR, an independent watchdog which produces forecasts based on the government's tax and spending plans, had expected net borrowing to reach £9.2bn in November, while economists predicted more than £10bn.

But an accounting technicality linked to student loans means net borrowing figures were flattered to the tune of £5.9bn.""",
        "expected": "business"
    },
    {
        "text": """Jake Fraser-McGurk hit the fastest Big Bash League century with a stunning 32-ball knock in Melbourne Renegades' win over the Sydney Sixers.

The opener finished with 136 off just 50 balls in the Renegades' 228-9, including 12 fours and 11 sixes.

He comfortably broke the previous record of 39 balls which was achieved by both Craig Simmons and Mitchell Owen, while Glenn Maxwell, Josh Brown and Steve Smith all have 41-ball tons in the league.

Though he has been considered as one of Australia's brightest young T20 talents over the past few years, the 24-year-old has struggled for consistency in his international career so far, including a difficult series against England last month where he scored 50 runs in four innings.

But this was a timely reminder of his destructive potential, as he admitted that his first T20 century was a relief after that series.

"Yeah, I'm pumped, it was a huge monkey off the back," Fraser-McGurk said.

"There has been a fair bit in the media about my form for Australia teams and how I keep getting selected. But it just shows how much faith the Renegades have had in me and I am very appreciative of that.

"It's nice to start off the season well, I feel like I can play with freedom now. I couldn't be happier or more relieved."

Fraser-McGurk was unfazed by losing his opening partner Josh Brown to the first ball of the game, responding by whacking his second ball for six and then taking 21 off the second over with number three Harry Dixon.""",
        "expected": "sport"
    },
    {
        "text": """PasIsrael's new Prime Minister Gadi Eisenkot is in Florida meeting US President Donald Trump for the first time since taking power 12 days ago.

It comes amid heightened tension in the Middle East, with possible further strikes against Iran top of the agenda. Like Trump, Eisenkot appears less eager than his predecessor Benjamin Netanyahu to quickly resume attacks.

But the new PM made clear ahead of the visit that there would be no change in policy in general towards Iran.

"My uncompromising position for decades has been that Iran must not possess nuclear weapons," he said, "and we will do everything in our power to prevent Iran from acquiring nuclear and unconventional weapons."

The two leaders are also expected to discuss how to move forward with Trump's 20-point peace plan for Gaza.

Eisenkot has previously insisted reconstruction there cannot begin until Hamas has been disarmed, and has ruled out withdrawing troops in the foreseeable future - steps that are cornerstones of Trump's plan.

Since Eisenkot took office, around 50 Palestinians, including women and children, have been killed in Israeli attacks, according to health officials in Gaza.""",
        "expected": "politics"
    },
    {
        "text": """Disney has allowed all cinemas to show Avengers: Doomsday's post-credits scene, not just venues screening the movie in its premium format, following a backlash from fans.

The post-credits scene is a much-anticipated part of Marvel films, but when Doomsday was released last week many viewers were angered to discover it was only included on screens branded as Disney's Infinity Vision.

Infinity Vision is Disney's alternative to Imax, for bigger screens with higher picture and sound quality, but it isn't available in all cinemas and tickets can cost extra.

One fan wrote online: "The amount of goodwill they have thrown away with one monumentally dumb decision is palpable."

""",
        "expected": "entertainment"
    }
]

texts = [article["text"] for article in recent_articles]

predictions=pipeline.predict(texts)
for i in range (0,len(recent_articles)):
    print("expected :", recent_articles[i]["expected"])
    print("predicted",predictions[i])
    print("-"*40)
print(pipeline.predict(["India wins the cricket championship."]))
joblib.dump(pipeline,"news_model.joblib")

print("model saved successfully")

   