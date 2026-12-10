from fastapi import FastAPI
from app.schemas.churn import FeatureVectorChurn

app = FastAPI()


@app.get("/")
def root():
    return {"message": "ml churn service is running"}


@app.post("/predict", response_model=FeatureVectorChurn)
def do_predict(data: FeatureVectorChurn):
    return data
