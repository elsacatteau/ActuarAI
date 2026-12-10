"""Modèles de machine learning (première version : Random Forest et Gradient Boosting).

La partie ML sera retravaillée ensuite (prétraitement, réglage, courbe d'apprentissage).
Ici, seul ce qui dépendait des corrections actuarielles a été adapté : la réserve est apprise
avec l'instant t comme variable explicative, et les très petits datasets (N < 8) sont gérés.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

VARIABLES_BASE = ["x", "m", "n", "i", "A", "m_prime", "generation"]
CIBLES = ["prime_unique", "prime_annuelle", "provision"]
SEUIL_EVALUATION = 8  # en dessous, pas assez de données pour séparer train / test


def variables_cible(cible: str) -> list[str]:
    """La réserve dépend aussi de l'instant t ; les primes n'en dépendent pas."""
    return VARIABLES_BASE + (["t"] if cible == "provision" else [])


def preparer_features(df: pd.DataFrame, colonnes: list[str]) -> pd.DataFrame:
    X = df[colonnes].copy()
    X["horizon_total"] = X["m_prime"] + X["n"]
    X["ratio_m_n"] = X["m"] / np.maximum(X["n"], 1)
    return X


def _modeles():
    return {
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", RandomForestRegressor(n_estimators=120, max_depth=10, random_state=42)),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "reg",
                    GradientBoostingRegressor(
                        n_estimators=120, learning_rate=0.06, max_depth=3, random_state=42
                    ),
                ),
            ]
        ),
    }


def entrainer_modeles(df: pd.DataFrame) -> dict:
    """Entraîne les modèles pour chaque cible. Retourne modèles ajustés et scores."""
    n_samples = len(df)
    evaluable = n_samples >= SEUIL_EVALUATION
    resultats = {}

    for cible in CIBLES:
        colonnes = variables_cible(cible)
        X = preparer_features(df, colonnes)
        y = df[cible].values
        if evaluable:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

        modeles_ajustes, scores = {}, {}
        for nom, pipe in _modeles().items():
            if evaluable:
                pipe.fit(X_train, y_train)
                preds = pipe.predict(X_test)
                n_splits = min(5, n_samples // 2)
                kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
                scores[nom] = {
                    "MAE": float(mean_absolute_error(y_test, preds)),
                    "RMSE": float(np.sqrt(mean_squared_error(y_test, preds))),
                    "R2_test": float(r2_score(y_test, preds)),
                    "R2_CV": float(np.mean(cross_val_score(pipe, X, y, cv=kf, scoring="r2"))),
                }
            else:
                scores[nom] = {"MAE": np.nan, "RMSE": np.nan, "R2_test": np.nan, "R2_CV": np.nan}
            pipe.fit(X, y)  # modèle final entraîné sur tout le dataset
            modeles_ajustes[nom] = pipe

        resultats[cible] = {"modeles": modeles_ajustes, "scores": scores, "colonnes": colonnes}
    return resultats


def predire_avec_ml(resultats_ml: dict, params: dict) -> dict:
    """params : x, m, n, i, A, m_prime, generation, t. Retourne {cible: {modèle: prédiction}}."""
    ligne = pd.DataFrame([params])
    predictions = {}
    for cible, info in resultats_ml.items():
        X = preparer_features(ligne, info["colonnes"])
        predictions[cible] = {nom: float(pipe.predict(X)[0]) for nom, pipe in info["modeles"].items()}
    return predictions
