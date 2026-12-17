from fastapi import FastAPI, HTTPException
from pandas.errors import EmptyDataError
from app.ml.training import train_churn_model
from app.schemas.churn import FeatureVectorChurn, DatasetRowChurn
from app.services.dataset import load_dataset, sample_dataset, get_info
from app.ml.preprocessing import get_split_info, prepare_data, split_dataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

app = FastAPI(title="ML Churn Service",
              description="A service for predicting customer churn and providing dataset information.", version="0.1.0")


@app.get("/")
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


@app.post("/model/train")
async def get_model_metrics():
    try:
        X, y = prepare_data()

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Dataset file not found"
        )

    except EmptyDataError:
        raise HTTPException(
            status_code=400,
            detail="CSV file is empty"
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    model = train_churn_model(X_train, y_train)
    predictions = model.predict(X_test)
    return {
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "accuracy": accuracy_score(y_test, predictions),
        "f1_score": f1_score(y_test, predictions)
    }
