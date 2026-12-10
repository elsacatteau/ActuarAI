"""Interface Streamlit : prix et réserves actuariels vs Machine Learning.

Lancement :  streamlit run app.py
"""

import pandas as pd
import streamlit as st

from actuariat import (
    AGES_X,
    CHEMIN_TABLE_PAR_DEFAUT,
    GENERATION_MAX,
    M_DIFFERES,
    M_PRIMES,
    MONTANTS_A,
    N_RENTES,
    TAUX,
    TableTGF05,
    generation_outil,
    prime_annuelle,
    prime_unique,
    provision,
)
from dataset import generer_dataset
from ml import entrainer_modeles, predire_avec_ml


@st.cache_resource
def charger_table():
    return TableTGF05(CHEMIN_TABLE_PAR_DEFAUT)


@st.cache_resource
def construire_modeles(taille_n: int, seed: int):
    df = generer_dataset(charger_table(), taille_n, seed)
    return df, entrainer_modeles(df)


def main():
    st.set_page_config(page_title="ActuarAI", layout="wide")
    st.title("ActuarAI — Rente viagère temporaire et différée")

    try:
        table = charger_table()
    except Exception as erreur:  # table absente ou mal formée : on s'arrête, pas de table de secours
        st.error(f"Impossible de charger la table TGF05 ({CHEMIN_TABLE_PAR_DEFAUT.name}) : {erreur}")
        st.stop()

    st.subheader("Dataset et contrat")
    col1, col2, col3 = st.columns(3)
    with col1:
        taille_n = st.slider("Taille du dataset N", min_value=1, max_value=200, value=120)
        x = st.selectbox("Âge x", AGES_X, index=1)
        m = st.selectbox("Nombre de primes m", M_PRIMES, index=2)
    with col2:
        n = st.selectbox("Nombre de rentes n", N_RENTES, index=2)
        m_prime = st.selectbox("Différé m'", M_DIFFERES, index=2)
        i = st.selectbox("Taux technique i", TAUX, index=2, format_func=lambda v: f"{v:.1%}")
    with col3:
        A = st.selectbox("Montant annuel de rente A", MONTANTS_A, index=4)
        t = st.number_input("Instant t de la réserve (années)", min_value=0, max_value=80, value=1, step=1)
        seed = st.number_input("Graine aléatoire", min_value=0, max_value=9999, value=42, step=1)

    generation = generation_outil(x)
    st.caption(
        f"Génération utilisée : {generation} (année en cours moins x, plafonnée à {GENERATION_MAX} "
        "car la TGF05 s'arrête à cette génération)."
    )

    if not st.button("Calculer et entraîner les modèles"):
        return

    with st.spinner("Génération du dataset et entraînement des modèles..."):
        df, resultats_ml = construire_modeles(int(taille_n), int(seed))

    actu = {
        "prime_unique": prime_unique(table, x, n, i, A, m_prime, generation),
        "prime_annuelle": prime_annuelle(table, x, m, n, i, A, m_prime, generation),
        "provision": provision(table, x, m, n, i, A, m_prime, generation, int(t)),
    }
    params = {"x": x, "m": m, "n": n, "i": i, "A": A, "m_prime": m_prime, "generation": generation, "t": int(t)}
    preds = predire_avec_ml(resultats_ml, params)

    st.subheader("Actuariel vs Machine Learning")
    noms = {"prime_unique": "Prime unique", "prime_annuelle": "Prime annuelle", "provision": f"Réserve (t={int(t)})"}
    lignes = []
    for modele in next(iter(preds.values())):
        ligne = {"Modèle ML": modele}
        for cible, libelle in noms.items():
            ligne[f"{libelle} (actuariel)"] = round(actu[cible], 4)
            ligne[f"{libelle} (ML)"] = round(preds[cible][modele], 4)
            ligne[f"{libelle} (écart)"] = round(preds[cible][modele] - actu[cible], 4)
        lignes.append(ligne)
    st.dataframe(pd.DataFrame(lignes), use_container_width=True)

    st.subheader("Paramètres et scores des modèles ML")
    if len(df) < 8:
        st.info("Dataset trop petit (N < 8) : pas de découpage train/test, les scores ne sont pas calculés.")
    scores = []
    for cible, info in resultats_ml.items():
        for modele, s in info["scores"].items():
            scores.append(
                {
                    "Cible": noms[cible],
                    "Modèle": modele,
                    "Variables": ", ".join(info["colonnes"]),
                    "MAE": s["MAE"],
                    "RMSE": s["RMSE"],
                    "R2 (test)": s["R2_test"],
                    "R2 (CV)": s["R2_CV"],
                }
            )
    st.dataframe(pd.DataFrame(scores).round(4), use_container_width=True)

    st.subheader("Aperçu du dataset généré")
    st.dataframe(df.head(20), use_container_width=True)


main()
