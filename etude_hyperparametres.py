"""Recherche des hyperparamètres (pour le rapport).  Lancement : python etude_hyperparametres.py

Le jeu de test (25 %) est mis de côté. GridSearchCV choisit les paramètres par validation
croisée répétée (5 plis répétés 5 fois, soit 25 scores par réglage) sur les 75 % restants,
puis on mesure le R² une seule fois sur le test. On affiche la moyenne et l'écart-type des
scores de validation croisée : l'écart-type mesure la stabilité du réglage d'un découpage
à l'autre.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, RepeatedKFold, train_test_split

from actuariat import TableTGF05
from dataset import generer_dataset
from ml import CIBLES, _modeles, preparer_features, variables_cible

GRILLES = {
    "Random Forest": {"pipe__reg__n_estimators": [60, 120, 200], "pipe__reg__max_depth": [5, 10, 15]},
    "Gradient Boosting": {
        "pipe__reg__n_estimators": [120, 250],
        "pipe__reg__max_depth": [2, 3, 4],
        "pipe__reg__learning_rate": [0.03, 0.06, 0.1],
    },
    "Ridge polynomial": {"pipe__reg__alpha": [0.01, 0.1, 1.0, 10.0]},
}

df = generer_dataset(TableTGF05(), 200, seed=42)
train, test = train_test_split(df, test_size=0.25, random_state=42)

# Validation croisée répétée : 5 plis, répétés 5 fois avec des découpages différents.
# Chaque réglage est donc évalué 25 fois, ce qui limite le choix sur du bruit.
validation_croisee = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)

lignes = []
for cible in CIBLES:
    colonnes = variables_cible(cible)
    for nom, modele in _modeles()[0].items():
        recherche = GridSearchCV(
            modele,
            GRILLES[nom],
            cv=validation_croisee,
            scoring="r2",
            n_jobs=-1,
        )
        recherche.fit(preparer_features(train, colonnes), train[cible])

        # cv_results_ contient, pour chaque réglage, la moyenne et l'écart-type des 25 scores.
        # On lit la ligne du meilleur réglage retenu par la recherche.
        meilleur = recherche.best_index_
        moyenne_cv = float(recherche.cv_results_["mean_test_score"][meilleur])
        ecart_type_cv = float(recherche.cv_results_["std_test_score"][meilleur])

        r2_test = float(r2_score(test[cible], recherche.predict(preparer_features(test, colonnes))))
        params = {k.split("__")[-1]: v for k, v in recherche.best_params_.items()}
        lignes.append(
            {
                "cible": cible,
                "modele": nom,
                "R2_CV_moyenne": round(moyenne_cv, 3),
                "R2_CV_ecart_type": round(ecart_type_cv, 3),
                "R2_test": round(r2_test, 3),
                "parametres": str(params),
            }
        )

resultats = pd.DataFrame(lignes)

# Affichage lisible : moyenne ± écart-type sur la validation croisée répétée.
affichage = resultats.copy()
affichage["R2_CV"] = affichage.apply(
    lambda ligne: f"{ligne['R2_CV_moyenne']:.3f} ± {ligne['R2_CV_ecart_type']:.3f}",
    axis=1,
)
affichage = affichage[["cible", "modele", "R2_CV", "R2_test", "parametres"]]
print(affichage.to_string(index=False))

resultats.to_csv("resultats_hyperparametres.csv", index=False, sep=";")
