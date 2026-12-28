# ML News Article Classifier

A machine learning application that classifies news articles into five categories using TF-IDF vectorization and Multinomial Logistic Regression. The trained model is exposed through a FastAPI backend.

## Features

- Classification into Business, Entertainment, Politics, Sport and Technology.
- Automated data cleaning and duplicate removal.
- TF-IDF feature extraction and multiclass classification.
- Model evaluation using precision, recall, F1-score and confusion matrices.
- Model serialization using Joblib.
- REST API with input validation, error handling and CORS configuration.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Data processing | Pandas |
| Dataset | Hugging Face Datasets |
| Machine learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Model serialization | Joblib |
| Backend | FastAPI, Pydantic, Uvicorn |
| Version control | Git, GitHub |
| Frontend | React and JavaScript (planned) |

## Dataset

The model is trained on the [BBC News dataset](https://huggingface.co/datasets/SetFit/bbc-news).

- Original dataset: 2,225 articles
- Duplicate articles removed: 99
- Cleaned dataset: 2,126 articles
- Training samples: 1,700
- Testing samples: 426
- Stratified 80:20 train/test split
- TF-IDF vocabulary: 26,908 features

## Model Performance

| Metric | Result |
|---|---:|
| Majority-class baseline accuracy | 23.71% |
| Logistic regression accuracy | 97.89% |
| Macro F1-score | 97.91% |
| Weighted F1-score | 97.89% |
| Correct predictions | 417/426 |

### Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## Running Locally

Clone the repository:

```bash
git clone https://github.com/omthakre111/ml-news-classifier.git
cd ml-news-classifier
```

Create a virtual environment and install dependencies (Windows PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

To train the model:

```bash
python train_model.py
```

To run the backend:

```bash
python -m uvicorn backend.main:app --reload
```

Access the interactive API documentation at:

http://127.0.0.1:8000/docs

## API Endpoint

**POST /predict**

Request:

```json
{
    "text": "Enter your news article here."
}
```

Example response:

```json
{
    "category": "sport"
}
```

## Model Limitations

- The training dataset contains articles from 2004–2005.
- Performance may decrease on modern terminology and short headlines.
- Overlapping news categories can result in incorrect predictions.
- The classifier is restricted to five predefined categories.
- Reported test accuracy does not guarantee equivalent performance on modern news.

## Development Roadmap

- [x] Data preparation and preprocessing
- [x] Model training and evaluation
- [x] Error analysis
- [x] Model serialization
- [x] FastAPI backend
- [ ] React frontend
- [ ] Frontend-backend integration
- [ ] Cloud deployment

## Project Status

Currently under development.