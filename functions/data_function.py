import numpy as np
import pandas as pd
import os
import joblib

from catboost import CatBoostClassifier

def create_features(df):
    df["year"] = df["date"] // 10000
    df["month"] = (df["date"] % 10000) // 100
    df["day"] = df["date"] % 100

    # синус/косинус кодирование дня года и часа
    df["day_of_year"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d").dt.dayofyear
    df["day_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    
    df["lat_norm"] = (df["lat"] - 36.5) / (41.0 - 36.5)
    df["lon_norm"] = (df["lon"] - 67.5) / (75.0 - 67.5)


    return df

def load_model_and_pipeline(target_col: str, base_path: str = "models"):
    # Пути к файлам
    model_path = os.path.join(base_path, f"{target_col}_catboost.cbm")
    pipeline_path = os.path.join(base_path, f"{target_col}_pipeline.pkl")
    
    # Проверка наличия
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ Model file not found: {model_path}")
    if not os.path.exists(pipeline_path):
        raise FileNotFoundError(f"❌ Pipeline file not found: {pipeline_path}")
    
    # Загружаем модель
    model = CatBoostClassifier()
    model.load_model(model_path, format="cbm")
    
    # Загружаем pipeline
    pipeline = joblib.load(pipeline_path)
    
    return model, pipeline

def load_all_models(target_columns, base_path="models"):
    """
    Загружает все модели и пайплайны в единый словарь.
    """
    models_dict = {}
    for target_col in target_columns:
        model, pipeline = load_model_and_pipeline(target_col, base_path=base_path)
        models_dict[target_col] = {
            "model": model,
            "pipeline": pipeline
        }
    return models_dict


def make_predictions_json(models_dict, X: pd.DataFrame):
    results = {}

    for target_col, assets in models_dict.items():
        model = assets["model"]
        pipeline = assets["pipeline"]

        # Трансформация данных
        X_proc = pipeline.transform(X)

        # Вероятности для всех классов
        probs = (100 * model.predict_proba(X_proc)).round()

        # Названия классов
        classes = model.classes_

        # Формируем список предсказаний по строкам
        preds_list = []
        for row_probs in probs:
            preds_list.append({
                cls: float(p) for cls, p in zip(classes, row_probs)
            })

        results[target_col] = preds_list

    return results


