from fastapi import FastAPI
from app.schemas.churn import FeatureVectorChurn, DatasetRowChurn
from app.services.dataset import load_dataset, sample_dataset, get_info

app = FastAPI()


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
