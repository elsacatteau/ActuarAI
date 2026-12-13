"""Tests unitaires simples pour vérifier la cohérence actuarielle et ML."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from actuariat import ANNEE_REFERENCE, TableTGF05, generation_outil, prime_annuelle, prime_unique, provision
from dataset import generer_dataset
from ml import ModelePrixSurA, entrainer_modeles, predictions_croisees, predire_avec_ml, preparer_features, variables_cible


def test_reserve_t0_egale_zero():
    table = TableTGF05("tgf05.csv")
    for x in [20, 30, 40, 50, 60]:
        gen = generation_outil(x, 2026)
        v0 = provision(table, x, 10, 10, 0.01, 800, 10, gen, 0)
        assert np.isclose(v0, 0.0, atol=1e-9), f"Attendu V0=0 pour x={x}, obtenu {v0}"


def test_proportionnalite_a_A():
    table = TableTGF05("tgf05.csv")
    gen = generation_outil(30, 2026)
    pu_100 = prime_unique(table, 30, 10, 0.01, 100, 10, gen)
    pu_800 = prime_unique(table, 30, 10, 0.01, 800, 10, gen)
    pa_100 = prime_annuelle(table, 30, 10, 10, 0.01, 100, 10, gen)
    pa_800 = prime_annuelle(table, 30, 10, 10, 0.01, 800, 10, gen)
    v5_100 = provision(table, 30, 10, 10, 0.01, 100, 10, gen, 5)
    v5_800 = provision(table, 30, 10, 10, 0.01, 800, 10, gen, 5)

    assert np.isclose(pu_800, 8.0 * pu_100)
    assert np.isclose(pa_800, 8.0 * pa_100)
    assert np.isclose(v5_800, 8.0 * v5_100)


def test_modele_prix_sur_A_avec_A_nul():
    X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0], "A": [0.0, 100.0, 200.0, 400.0]})
    y = np.array([0.0, 500.0, 1000.0, 2000.0])
    mod = ModelePrixSurA(Ridge(alpha=1.0))
    mod.fit(X, y)
    preds = mod.predict(X)
    assert preds.shape == (4,)
    assert np.all(np.isfinite(preds))
    assert np.isclose(preds[0], 0.0)


def test_pipeline_ml_et_prediction():
    table = TableTGF05("tgf05.csv")
    df = generer_dataset(table, 25, seed=42)
    res = entrainer_modeles(df, n_estimators=20, max_depth=5, learning_rate=0.06, ridge_alpha=1.0, seed=42)
    params = {"x": 30, "m": 10, "n": 10, "i": 0.01, "A": 800, "m_prime": 10, "generation": 1996, "t": 5}
    preds = predire_avec_ml(res, params)
    for cible in ["prime_unique", "prime_annuelle", "provision"]:
        assert cible in preds
        for modele, val in preds[cible].items():
            assert np.isfinite(val), f"Valeur non finie pour {cible} / {modele}"

def test_generation_independante_de_l_annee_en_cours():
    # L'année de référence est fixe : le résultat ne change pas d'une année à l'autre.
    assert ANNEE_REFERENCE == 2026
    assert generation_outil(40) == 1986
    assert generation_outil(20) == 2005  # plafonnée à 2005


def test_variables_temps_restant_pour_la_reserve():
    table = TableTGF05("tgf05.csv")
    df = generer_dataset(table, 10, seed=1)
    X = preparer_features(df, variables_cible("provision"))
    assert (X["annees_restantes"] >= 0).all()
    assert (X["primes_restantes"] >= 0).all()
    assert "annees_restantes" not in preparer_features(df, variables_cible("prime_unique"))


def test_predictions_croisees():
    table = TableTGF05("tgf05.csv")
    df = generer_dataset(table, 30, seed=3)
    exact, estime = predictions_croisees(df, "prime_unique", "Random Forest", n_estimators=10)
    assert exact.shape == estime.shape == (30,)
    assert np.all(np.isfinite(estime))
