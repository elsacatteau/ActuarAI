"""Modèles de machine learning : Random Forest, Gradient Boosting et Ridge."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, learning_curve, train_test_split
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


def _modeles(
    n_estimators: int = 120,
    max_depth: int = 10,
    learning_rate: float = 0.06,
    ridge_alpha: float = 1.0,
    seed: int = 42,
):
    pipes = {
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=seed)),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "reg",
                    GradientBoostingRegressor(
                        n_estimators=n_estimators,
                        learning_rate=learning_rate,
                        max_depth=min(max_depth, 4),
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "Ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=ridge_alpha, random_state=seed)),
            ]
        ),
    }
    params_affiches = {
        "Random Forest": f"n_estimators={n_estimators}, max_depth={max_depth}",
        "Gradient Boosting": f"n_estimators={n_estimators}, max_depth={min(max_depth, 4)}, lr={learning_rate}",
        "Ridge": f"alpha={ridge_alpha}",
    }
    return pipes, params_affiches


def entrainer_modeles(
    df: pd.DataFrame,
    n_estimators: int = 120,
    max_depth: int = 10,
    learning_rate: float = 0.06,
    ridge_alpha: float = 1.0,
    seed: int = 42,
) -> dict:
    """Entraîne les modèles pour chaque cible. Retourne modèles ajustés, scores et paramètres."""
    n_samples = len(df)
    evaluable = n_samples >= SEUIL_EVALUATION
    resultats = {}
    _, params_affiches = _modeles(n_estimators, max_depth, learning_rate, ridge_alpha, seed)

    for cible in CIBLES:
        colonnes = variables_cible(cible)
        X = preparer_features(df, colonnes)
        y = df[cible].values
        if evaluable:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed)

        pipes_cible, _ = _modeles(n_estimators, max_depth, learning_rate, ridge_alpha, seed)
        modeles_ajustes, scores = {}, {}
        for nom, pipe in pipes_cible.items():
            if evaluable:
                pipe.fit(X_train, y_train)
                preds = pipe.predict(X_test)
                n_splits = min(5, n_samples // 2)
                kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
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

        resultats[cible] = {
            "modeles": modeles_ajustes,
            "scores": scores,
            "colonnes": colonnes,
            "params": params_affiches,
        }
    return resultats


def predire_avec_ml(resultats_ml: dict, params: dict) -> dict:
    """params : x, m, n, i, A, m_prime, generation, t. Retourne {cible: {modèle: prédiction}}."""
    ligne = pd.DataFrame([params])
    predictions = {}
    for cible, info in resultats_ml.items():
        X = preparer_features(ligne, info["colonnes"])
        predictions[cible] = {nom: float(pipe.predict(X)[0]) for nom, pipe in info["modeles"].items()}
    return predictions


def calculer_courbe_apprentissage(
    df: pd.DataFrame,
    cible: str,
    nom_modele: str,
    n_estimators: int = 120,
    max_depth: int = 10,
    learning_rate: float = 0.06,
    ridge_alpha: float = 1.0,
    seed: int = 42,
):
    """Calcule les tailles d'entraînement et les RMSE train / validation pour la courbe d'apprentissage."""
    colonnes = variables_cible(cible)
    X = preparer_features(df, colonnes)
    y = df[cible].values
    pipes, _ = _modeles(n_estimators, max_depth, learning_rate, ridge_alpha, seed)
    n_splits = min(5, max(2, len(df) // 2))
    train_sizes, train_scores, val_scores = learning_curve(
        pipes[nom_modele],
        X,
        y,
        cv=n_splits,
        train_sizes=np.linspace(0.25, 1.0, 5),
        scoring="neg_root_mean_squared_error",
    )
    return train_sizes, -train_scores.mean(axis=1), -val_scores.mean(axis=1)
