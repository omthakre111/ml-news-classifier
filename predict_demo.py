import joblib
pipeline=joblib.load("news_model.joblib")

article = input("Enter a news article: ")

prediction = pipeline.predict([article])

print("Predicted category:", prediction[0])

print(pipeline.classes_)
print(pipeline.predict_proba([article]).round(3))