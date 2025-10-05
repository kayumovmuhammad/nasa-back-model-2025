import numpy as np
import pandas as pd

from fastapi.middleware.cors import CORSMiddleware
from functions.data_function import create_features, load_all_models, make_predictions_json
from fastapi import FastAPI

INPUT_COLUMNS = ["lat", "lon", "date", "hour"]
TARGET_COLUMNS = ["temperature_class", "precipitation_class", "wind_class", "cloudiness_class"]


models_dict = load_all_models(TARGET_COLUMNS)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/get_info")
async def get_info(lat: float, lon: float, date: str, hour: int):
    date_int = int(date.replace("-", ""))
    input_data = { "lat": [lat], "lon": [lon], "date": [date_int], "hour": [hour] }
    df = pd.DataFrame(input_data)
    df = create_features(df)
    df = df.drop(columns=input_data.keys())
    print(df)
    # print(input_data)

    # Получаем предсказания
    predictions = make_predictions_json(models_dict, df)

    return {"predictions": predictions}
