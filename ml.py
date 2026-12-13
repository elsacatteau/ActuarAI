"""Modèles de machine learning : Random Forest, Gradient Boosting et Ridge polynomial."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

VARIABLES_BASE = ["x", "m", "n", "i", "A", "m_prime", "generation"]
CIBLES = ["prime_unique", "prime_annuelle", "provision"]
SEUIL_EVALUATION = 8  # en dessous, pas assez de données pour séparer train / test


def variables_cible(cible: str) -> list[str]:
    """La réserve dépend aussi de l'instant t ; les primes n'en dépendent pas."""
    return VARIABLES_BASE + (["t"] if cible == "provision" else [])


def preparer_features(df: pd.DataFrame, colonnes: list[str]) -> pd.DataFrame:
    """Variables d'entrée des modèles : paramètres du contrat + quelques variables calculées."""
    X = df[colonnes].copy()
    X["horizon_total"] = X["m_prime"] + X["n"]
    X["ratio_m_n"] = X["m"] / np.maximum(X["n"], 1)
    if "t" in X:
        # La réserve dépend de ce qu'il reste à payer et à recevoir à l'instant t.
        horizon = np.maximum(X["m"], X["m_prime"] + X["n"])
        X["annees_restantes"] = horizon - X["t"]
        X["primes_restantes"] = np.maximum(X["m"] - X["t"], 0)
        X["rentes_restantes"] = np.clip(X["m_prime"] + X["n"] - X["t"], 0, X["n"])
        X["t_moins_differe"] = X["t"] - X["m_prime"]
    return X


class ModelePrixSurA(RegressorMixin, BaseEstimator):
    """Apprend le montant pour 1 euro de rente (y / A), puis remultiplie par A.

    Primes et réserve sont proportionnelles à A (cf. formules actuarielles) :
    inutile de faire apprendre cette relation au modèle.
    """

    def __init__(self, pipe):
        self.pipe = pipe

    def fit(self, X, y):
        A_vals = X["A"].to_numpy(dtype=float)
        y_vals = np.asarray(y, dtype=float)
        cible_normalisee = np.where(A_vals != 0.0, y_vals / np.where(A_vals != 0.0, A_vals, 1.0), 0.0)
        self.pipe_ = clone(self.pipe).fit(X.drop(columns="A"), cible_normalisee)
        return self

    def predict(self, X):
        A_vals = X["A"].to_numpy(dtype=float)
        return self.pipe_.predict(X.drop(columns="A")) * A_vals


def _construire_pipes(
    n_estimators: int = 120,
    max_depth: int = 10,
    learning_rate: float = 0.06,
    ridge_alpha: float = 1.0,
    seed: int = 42,
):
    pipes = {
        "Random Forest": ModelePrixSurA(
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "reg",
                        RandomForestRegressor(
                            n_estimators=n_estimators,
                            max_depth=max_depth,
                            random_state=seed,
                        ),
                    ),
                ]
            )
        ),
        "Gradient Boosting": ModelePrixSurA(
            Pipeline(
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
            )
        ),
        # Degré 2 : ajoute les carrés et les produits de variables (ex. n * i)
        "Ridge polynomial": ModelePrixSurA(
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                    ("scaler_poly", StandardScaler()),
                    ("reg", Ridge(alpha=ridge_alpha, random_state=seed)),
                ]
            )
        ),
    }
    params_affiches = {
        "Random Forest": f"n_estimators={n_estimators}, max_depth={max_depth}",
        "Gradient Boosting": f"n_estimators={n_estimators}, max_depth={min(max_depth, 4)}, lr={learning_rate}",
        "Ridge polynomial": f"degré=2, alpha={ridge_alpha}",
    }
    return pipes, params_affiches


def _modeles(
    n_estimators: int = 120,
    max_depth: int = 10,
    learning_rate: float = 0.06,
    ridge_alpha: float = 1.0,
    seed: int = 42,
):
    return _construire_pipes(n_estimators, max_depth, learning_rate, ridge_alpha, seed)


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
    _, params_affiches = _construire_pipes(n_estimators, max_depth, learning_rate, ridge_alpha, seed)

    for cible in CIBLES:
        colonnes = variables_cible(cible)
        X = preparer_features(df, colonnes)
        y = df[cible].values
        pipes_cible, _ = _construire_pipes(n_estimators, max_depth, learning_rate, ridge_alpha, seed)
        modeles_ajustes, scores = {}, {}

        if evaluable:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed)
            n_splits = min(5, n_samples // 2)
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

        for nom, pipe in pipes_cible.items():
            if evaluable:
                pipe_eval = clone(pipe)
                pipe_eval.fit(X_train, y_train)
                preds = pipe_eval.predict(X_test)
                scores[nom] = {
                    "MAE": float(mean_absolute_error(y_test, preds)),
                    "RMSE": float(np.sqrt(mean_squared_error(y_test, preds))),
                    "R2_test": float(r2_score(y_test, preds)),
                    "R2_CV": float(np.mean(cross_val_score(clone(pipe), X, y, cv=kf, scoring="r2"))),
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
    pipes, _ = _construire_pipes(n_estimators, max_depth, learning_rate, ridge_alpha, seed)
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


def predictions_croisees(
    df: pd.DataFrame,
    cible: str,
    nom_modele: str,
    n_estimators: int = 120,
    max_depth: int = 10,
    learning_rate: float = 0.06,
    ridge_alpha: float = 1.0,
    seed: int = 42,
):
    """Estimations « honnêtes » : chaque contrat est prédit par un modèle qui ne l'a jamais vu.

    Retourne (valeurs exactes, estimations) pour comparer les deux sur un graphique.
    """
    colonnes = variables_cible(cible)
    X = preparer_features(df, colonnes)
    y = df[cible].values
    pipes, _ = _construire_pipes(n_estimators, max_depth, learning_rate, ridge_alpha, seed)
    n_splits = min(5, max(2, len(df) // 2))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return y, cross_val_predict(pipes[nom_modele], X, y, cv=kf)
