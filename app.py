from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import os

# --------- MODEL LOADING ---------
MODEL_DIR = "models"

model = joblib.load(os.path.join(MODEL_DIR, "svc_model.pkl"))
vectorizer = joblib.load(os.path.join(MODEL_DIR, "svc_vectorizer.pkl"))
label_encoder = joblib.load(os.path.join(MODEL_DIR, "svc_labelencoder.pkl"))

app = FastAPI(title="Persian News Classifier API", version="1.0")


# --------- REQUEST MODEL ---------
class InputText(BaseModel):
    text: str


# --------- API ROUTE ---------
@app.post("/predict")
def predict(data: InputText):

    # Vectorize input
    text_vec = vectorizer.transform([data.text])

    # Predict label
    class_id = model.predict(text_vec)[0]
    predicted_label = label_encoder.inverse_transform([class_id])[0]

    # ---- Confidence Handling ----
    try:
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(text_vec)[0][class_id])
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(text_vec)[0]
            probs = np.exp(scores) / np.sum(np.exp(scores))  # softmax
            prob = float(probs[class_id])
        else:
            prob = None
    except:
        prob = None

    return {
        "model": "LinearSVC",
        "prediction": predicted_label,
        "class_id": int(class_id),
        "confidence": prob,
        "input_text": data.text
    }
