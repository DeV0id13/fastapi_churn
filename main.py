from fastapi import FastAPI
from app.schemas.churn import FeatureVectorChurn, DatasetRowChurn
from app.services.dataset import load_dataset, sample_dataset, get_info
from app.ml.preprocessing import get_split_info

app = FastAPI(title="ML Churn Service",
              description="A service for predicting customer churn and providing dataset information.", version="0.1.0")


@app.get("/health")
async def health_check():
    return {"message": "ml churn service is running"}


@app.post("/predict", response_model=FeatureVectorChurn)
async def do_predict(data: FeatureVectorChurn):
    return data


@app.get("/dataset/preview", response_model=list[DatasetRowChurn] | str)
async def get_dataset(n: int = 1):
    return sample_dataset(load_dataset(), n)


@app.get("/dataset/info")
async def get_dataset_info():
    return get_info(load_dataset())


@app.get("/dataset/split-info")
async def get_split_dataset_info():
    return get_split_info()
