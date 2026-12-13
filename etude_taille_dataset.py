"""Choix de la taille N du dataset (pour le rapport).  Lancement : python etude_taille_dataset.py

Pour chaque N, on tire plusieurs datasets (graines différentes), on entraîne les modèles avec les
réglages par défaut de l'application et on relève le R² en validation croisée. On garde la médiane
des tirages : elle est moins sensible aux tirages malchanceux que la moyenne.
"""

import warnings

import numpy as np
import pandas as pd

from actuariat import TableTGF05
from dataset import generer_dataset
from ml import entrainer_modeles

warnings.filterwarnings("ignore")

TAILLES = [25, 50, 100, 150, 200]
GRAINES = [1, 2, 3, 4, 5]

table = TableTGF05()
mesures = []
for taille in TAILLES:
    for graine in GRAINES:
        df = generer_dataset(table, taille, graine)
        resultats = entrainer_modeles(df, n_estimators=100, seed=graine)
        for cible, info in resultats.items():
            for modele, scores in info["scores"].items():
                mesures.append({"N": taille, "cible": cible, "modele": modele, "R2_CV": scores["R2_CV"]})

brut = pd.DataFrame(mesures)
resume = brut.groupby(["cible", "modele", "N"])["R2_CV"].median().round(3).reset_index()
resume = resume.rename(columns={"R2_CV": "R2_CV_mediane"})
tableau = resume.pivot_table(index=["cible", "modele"], columns="N", values="R2_CV_mediane").reset_index()
print(tableau.to_string(index=False))
resume.to_csv("resultats_taille_dataset.csv", index=False, sep=";")
