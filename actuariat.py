"""Calculs actuariels pour une rente viagère temporaire et différée (table TGF05).

Contrat étudié : une rente A versée en fin d'année, pendant n ans au plus, après un
différé de m' ans. Les primes sont payées en début d'année pendant m ans.

Notations (cours d'actuariat) : v = 1/(1+i) et kE_x = v^k * l_{x+k} / l_x.
    Prime unique   U = A * somme_{k=m'+1}^{m'+n} kE_x
    Annuité primes a = somme_{k=0}^{m-1} kE_x
    Prime annuelle P = U / a
    Réserve        V_t = (valeur des rentes restantes) - P * (valeur des primes restantes)

Les l_x sont lus dans la colonne de la génération de l'assuré (table par génération).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Valeurs possibles des paramètres (cahier des charges)
AGES_X = [20, 30, 40, 50, 60]
M_PRIMES = [1, 5, 10, 20, 30, 40]
M_DIFFERES = [0, 1, 5, 10, 20, 30, 40]
N_RENTES = [1, 5, 10, 20, 30, 40]
TAUX = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025]
MONTANTS_A = [50, 100, 200, 400, 800, 1000, 2000]

# Limites de la table TGF05
AGE_MAX = 120
GENERATION_MIN = 1900
GENERATION_MAX = 2005
ANNEE_DEBUT_TABLE = 1996  # chaque génération commence à l'âge (1996 - génération)

# Année de référence fixe (et non l'année en cours) : les résultats et les exemples du guide
# restent ainsi identiques d'une année à l'autre.
ANNEE_REFERENCE = 2026

CHEMIN_TABLE_PAR_DEFAUT = Path(__file__).with_name("tgf05.csv")


class TableTGF05:
    """Table TGF05 : nombre de survivants l_x par génération et par âge."""

    def __init__(self, chemin=CHEMIN_TABLE_PAR_DEFAUT):
        # sep=None : accepte les virgules comme les points-virgules (fichier enregistré par Excel)
        df = pd.read_csv(chemin, sep=None, engine="python", encoding="utf-8-sig")
        df.columns = [str(c).strip().lower() for c in df.columns]
        manquantes = {"age", "generation", "lx"} - set(df.columns)
        if manquantes:
            raise ValueError(
                f"Colonnes manquantes dans {chemin} : {sorted(manquantes)} "
                "(attendu : age, generation, lx)."
            )
        self._l: dict[int, np.ndarray] = {}
        for gen, groupe in df.groupby("generation"):
            tableau = np.full(AGE_MAX + 1, np.nan)
            tableau[groupe["age"].astype(int).to_numpy()] = groupe["lx"].astype(float).to_numpy()
            self._l[int(gen)] = tableau
        if not self._l:
            raise ValueError(f"La table {chemin} est vide.")

    def generations(self) -> list[int]:
        return sorted(self._l)

    def age_min(self, generation: int) -> int:
        """Premier âge disponible pour cette génération."""
        return int(np.flatnonzero(~np.isnan(self._l[generation]))[0])

    def generation_valide(self, x: int, generation: int) -> bool:
        return generation in self._l and x >= self.age_min(generation)

    def generations_possibles(self, x: int) -> list[int]:
        """Générations pour lesquelles l'âge x existe dans la table."""
        return [g for g in self.generations() if x >= self.age_min(g)]

    def survie(self, generation: int, age: int, kmax: int) -> np.ndarray:
        """Tableau s avec s[k] = l_{age+k} / l_{age}, pour k = 0 .. kmax.

        Après le dernier âge de la table (ou après 120 ans), il n'y a plus de survivant : s = 0.
        """
        if generation not in self._l:
            raise ValueError(f"Génération {generation} absente de la table TGF05 (1900 à 2005).")
        if age < self.age_min(generation):
            raise ValueError(
                f"Âge {age} non disponible pour la génération {generation} "
                f"(la table commence à {self.age_min(generation)} ans)."
            )
        s = np.zeros(kmax + 1)
        if age > AGE_MAX:
            return s
        tableau = self._l[generation]
        l0 = tableau[age]
        if np.isnan(l0) or l0 <= 0:
            return s
        ages = age + np.arange(kmax + 1)
        dans_la_table = ages <= AGE_MAX
        l = np.nan_to_num(tableau[ages[dans_la_table]], nan=0.0)
        s[dans_la_table] = l / l0
        return s


def generation_outil(x: int, annee: int | None = None) -> int:
    """Génération déduite de l'âge pour l'outil : année de référence - x, plafonnée à 2005."""
    annee = annee if annee is not None else ANNEE_REFERENCE
    return min(annee - x, GENERATION_MAX)


def prime_unique(table, x, n, i, A, m_prime, generation) -> float:
    v = 1.0 / (1.0 + i)
    k = np.arange(m_prime + 1, m_prime + n + 1)
    s = table.survie(generation, x, m_prime + n)
    return float(A * np.sum(v**k * s[k]))


def annuite_primes(table, x, m, i, generation) -> float:
    v = 1.0 / (1.0 + i)
    k = np.arange(m)
    s = table.survie(generation, x, m - 1)
    return float(np.sum(v**k * s[k]))


def prime_annuelle(table, x, m, n, i, A, m_prime, generation) -> float:
    denom = annuite_primes(table, x, m, i, generation)
    if denom <= 0.0:
        return 0.0
    return prime_unique(table, x, n, i, A, m_prime, generation) / denom


def provision(table, x, m, n, i, A, m_prime, generation, t) -> float:
    """Réserve prospective à l'instant t, juste avant le paiement de la prime de l'année t.

    V_t = A * somme_{k=max(m'+1,t+1)}^{m'+n} (k-t)E_{x+t}  -  P * somme_{k=t}^{m-1} (k-t)E_{x+t}
    """
    if t < 0:
        raise ValueError("t doit être positif ou nul.")
    if x + t > AGE_MAX:
        return 0.0
    kmax = max(m_prime + n, m) - t
    if kmax < 0:
        return 0.0
    v = 1.0 / (1.0 + i)
    s = table.survie(generation, x + t, kmax)

    k_rentes = np.arange(max(m_prime + 1, t + 1), m_prime + n + 1)
    va_rentes = A * np.sum(v ** (k_rentes - t) * s[k_rentes - t]) if k_rentes.size else 0.0

    k_primes = np.arange(t, m)
    if k_primes.size:
        P = prime_annuelle(table, x, m, n, i, A, m_prime, generation)
        va_primes = P * np.sum(v ** (k_primes - t) * s[k_primes - t])
    else:
        va_primes = 0.0
    return float(va_rentes - va_primes)