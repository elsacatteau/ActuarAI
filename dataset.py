"""Génération du dataset : N contrats tirés au hasard et leurs prix actuariels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from actuariat import (
    AGES_X,
    M_DIFFERES,
    M_PRIMES,
    MONTANTS_A,
    N_RENTES,
    TAUX,
    prime_annuelle,
    prime_unique,
    provision,
)


def generer_dataset(table, taille_n: int, seed: int = 42) -> pd.DataFrame:
    """Tire taille_n contrats (taille_n de 1 à 200) et calcule prime unique, prime annuelle, réserve.

    Chaque paramètre est tiré au hasard dans les valeurs du cahier des charges. La génération est
    tirée au hasard parmi celles où l'âge x existe dans la TGF05 (génération >= 1996 - x, <= 2005).
    L'instant t de la réserve est tiré entre 1 et max(m, m'+n) (la réserve vaut 0 en fin de contrat).
    """
    rng = np.random.default_rng(seed)
    lignes = []
    for _ in range(int(taille_n)):
        x = int(rng.choice(AGES_X))
        m = int(rng.choice(M_PRIMES))
        m_prime = int(rng.choice(M_DIFFERES))
        n = int(rng.choice(N_RENTES))
        i = float(rng.choice(TAUX))
        A = int(rng.choice(MONTANTS_A))
        generation = int(rng.choice(table.generations_possibles(x)))
        t = int(rng.integers(1, max(m, m_prime + n) + 1))

        lignes.append(
            {
                "x": x,
                "m": m,
                "n": n,
                "i": i,
                "A": A,
                "m_prime": m_prime,
                "generation": generation,
                "t": t,
                "prime_unique": prime_unique(table, x, n, i, A, m_prime, generation),
                "prime_annuelle": prime_annuelle(table, x, m, n, i, A, m_prime, generation),
                "provision": provision(table, x, m, n, i, A, m_prime, generation, t),
            }
        )
    return pd.DataFrame(lignes)


def resumer_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Retourne un résumé statistique simple (moyenne, écart-type, min, médiane, max)."""
    if df.empty:
        return pd.DataFrame()
    desc = df.describe().T[["count", "mean", "std", "min", "50%", "max"]]
    return desc.rename(columns={"50%": "median"})