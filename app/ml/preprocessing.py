import pandas as pd
from sklearn.model_selection import train_test_split

from app.services.dataset import load_dataset

NUMERICAL_FEATURES = ["monthly_fee", "usage_hours", "support_requests", "account_age_months", "failed_payments",
                      "autopay_enabled"]
CATEGORICAL_FEATURES = ["region", "device_type", "payment_method"]


def prepare_data() -> tuple[pd.DataFrame, pd.Series]:
    dataset = load_dataset()
    X = dataset.drop(columns=["churn"])
    y = dataset["churn"]
    return X, y


def split_dataset(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state,
                                                        stratify=y)
    return X_train, X_test, y_train, y_test


def get_split_info() -> dict[str, dict[str, tuple[int, int] | tuple[int, ...] | int]]:
    X, y = prepare_data()
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    return {
        "train": {
            "X": X_train.shape,
            "y": y_train.shape,
            "churn_0": int((y_train == 0).sum()),
            "churn_1": int((y_train == 1).sum()),
        },
        "test": {
            "X": X_test.shape,
            "y": y_test.shape,
            "churn_0": int((y_test == 0).sum()),
            "churn_1": int((y_test == 1).sum()),
        }
    }
