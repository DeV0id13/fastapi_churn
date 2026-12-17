from typing import Any, Hashable

from pandas import read_csv, DataFrame
from pathlib import Path

from pydantic import ValidationError

from app.schemas.churn import DatasetRowChurn


def load_dataset(path: Path = Path(__file__).resolve().parents[2] / "data" / "churn_dataset.csv") -> DataFrame:
    dataset = read_csv(path).dropna()
    if dataset.empty:
        raise ValueError("Dataset is empty after cleaning")
    try:
        dataset = [DatasetRowChurn.model_validate(row).model_dump() for row in dataset.to_dict("records")]
    except ValidationError as exc:
        raise
    return DataFrame(dataset)


def sample_dataset(dataset: DataFrame, n: int) -> str | list[dict[Hashable, Any]]:
    if not (0 < n <= len(dataset)):
        return "Количество строк должно быть 0 < n <= len(dataset)"

    return dataset.head(n).to_dict("records")


def get_info(dataset: DataFrame) -> dict[str, int | list[str] | dict[str, int]]:
    return {
        "rows": len(dataset),
        "columns": dataset.shape[1],
        "features": dataset.columns.drop("churn").to_list(),
        "churn_distribution": {
            "0": int((dataset["churn"] == 0).sum()),
            "1": int((dataset["churn"] == 1).sum()),
        }
    }
