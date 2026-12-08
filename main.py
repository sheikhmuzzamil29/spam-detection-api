from fastapi import FastAPI
import joblib
app=FastAPI()
model=joblib.load("spam_model.joblib")
@app.get("/")
def home():
    return{
        "message":"Spam detection api is running"
    }

from pydantic import BaseModel, Field

class MessageRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=5000
    )
@app.post("/predict")
def predict_spam(request: MessageRequest):

    message = request.message

    # Get spam probability
    spam_index = list(model.classes_).index("spam")
    probability = model.predict_proba([message])[0][spam_index]

    # Classification threshold
    threshold = 0.5

    prediction = "spam" if probability >= threshold else "ham"

    return {
        "message": message,
        "prediction": prediction,
        "spam_probability": round(float(probability) * 100, 2)
    }
