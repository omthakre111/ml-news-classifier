from fastapi import FastAPI,HTTPException
from pathlib import Path
from pydantic import BaseModel
import joblib
from fastapi.middleware.cors import CORSMiddleware
import os
app=FastAPI(title="News Classifier API")
allowed_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["POST"],
    allow_headers=["Content-Type"]
)

model_path = Path(__file__).resolve().parent.parent/"news_model.joblib"

pipeline=joblib.load(model_path)
print("model loaded successfully")

class Article(BaseModel):
    text:str

@app.post("/predict")
def predict(article:Article):
    text=article.text.strip()
    if not text:
        raise HTTPException(
            status_code=400,
            detail="Article text cannot be empty."
        )
    prediction=pipeline.predict([article.text])
    return {"category" : str(prediction[0])}



