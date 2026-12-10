"""Interface Streamlit : prix et réserves actuariels vs Machine Learning.

Lancement :  streamlit run app.py
"""

import matplotlib.pyplot as plt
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
from dataset import generer_dataset, resumer_dataset
from ml import calculer_courbe_apprentissage, entrainer_modeles, predire_avec_ml


def appliquer_style_web():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

        :root {
            --nuit: #1b1f4b;
            --framboise: #c41e78;
            --framboise-fonce: #9e1760;
            --turquoise: #0f8f82;
            --fond: #f4f6fc;
            --trait: #d9def0;
            --encre-douce: #4b5278;
            --police-titre: 'Bricolage Grotesque', 'Segoe UI', system-ui, sans-serif;
            --police-texte: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif;
        }

        .stApp { background-color: var(--fond); }
        header[data-testid="stHeader"] { background: transparent; }
        footer { visibility: hidden; }
        .block-container { padding-top: 2.2rem !important; max-width: 1180px !important; }
        .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button, .stApp textarea {
            font-family: var(--police-texte) !important;
        }
        .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
            font-family: var(--police-titre) !important;
            color: var(--nuit);
            letter-spacing: -0.01em;
        }

        .hero-banner {
            background: var(--nuit);
            border-radius: 18px;
            padding: 1.8rem 2.3rem;
            margin-bottom: 1.5rem;
        }
        .hero-banner h1 {
            margin: 0 !important;
            padding: 0 !important;
            font-size: 2.05rem;
            line-height: 1.1;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #ffffff !important;
        }
        .hero-banner p {
            margin: 0.65rem 0 0 0;
            max-width: 52rem;
            font-size: 0.98rem;
            line-height: 1.5;
            color: #c9cef0 !important;
        }

        .section-bubble {
            font-family: var(--police-titre);
            color: var(--nuit);
            font-weight: 800;
            font-size: 1.65rem;
            letter-spacing: -0.02em;
            margin: 0.2rem 0 0.9rem 0;
        }

        [data-testid="stWidgetLabel"] p {
            color: var(--encre-douce);
            font-weight: 600;
            font-size: 0.94rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff;
            border-color: var(--trait) !important;
            border-radius: 14px !important;
        }

        div.stButton > button[kind="primary"] {
            background-color: var(--framboise) !important;
            border: none !important;
            color: #ffffff !important;
            border-radius: 999px !important;
            padding: 0.6rem 1.9rem !important;
            font-weight: 600 !important;
            font-size: 0.98rem !important;
            transition: background-color 0.15s ease;
        }
        div.stButton > button[kind="primary"] p { color: #ffffff !important; }
        div.stButton > button[kind="primary"]:hover { background-color: var(--framboise-fonce) !important; }

        div[data-baseweb="tab-list"] { gap: 0.5rem; }
        button[data-baseweb="tab"] p {
            font-weight: 600;
            font-size: 0.98rem;
            color: var(--encre-douce);
        }
        button[data-baseweb="tab"][aria-selected="true"] p { color: var(--nuit); }
        div[data-baseweb="tab-highlight"] { background-color: var(--framboise) !important; height: 3px !important; }
        div[data-baseweb="tab-border"] { background-color: var(--trait) !important; }

        div[data-testid="stDataFrame"] {
            border: 1px solid var(--trait);
            border-radius: 12px;
            overflow: hidden;
        }
        </style>

        <div class="hero-banner">
            <div>
                <h1>ActuarAI — Rente viagère temporaire et différée</h1>
                <p>Calcul actuariel sous table TGF05 et estimation par Machine Learning (Random Forest, Gradient Boosting et Ridge)</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def charger_table():
    return TableTGF05(CHEMIN_TABLE_PAR_DEFAUT)


@st.cache_resource
def construire_modeles(
    taille_n: int,
    seed: int,
    n_estimators: int,
    max_depth: int,
    learning_rate: float,
    ridge_alpha: float,
):
    df = generer_dataset(charger_table(), taille_n, seed)
    return df, entrainer_modeles(
        df,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        ridge_alpha=ridge_alpha,
        seed=seed,
    )


def main():
    st.set_page_config(page_title="ActuarAI", layout="wide")
    appliquer_style_web()

    try:
        table = charger_table()
    except Exception as erreur:
        st.error(f"Impossible de charger la table TGF05 ({CHEMIN_TABLE_PAR_DEFAUT.name}) : {erreur}")
        st.stop()

    st.markdown('<div class="section-bubble">Paramètres du contrat et du dataset</div>', unsafe_allow_html=True)

    with st.container(border=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            taille_n = st.slider(
                "Taille du dataset simulé (N)",
                min_value=1,
                max_value=200,
                value=120,
                help="Nombre de contrats tirés au hasard pour entraîner les modèles ML (de 1 à 200).",
            )
            x = st.selectbox(
                "Âge de l'assuré (x)",
                AGES_X,
                index=1,
                help="Âge de l'assuré à la souscription.",
            )
            m = st.selectbox(
                "Nombre de primes (m)",
                M_PRIMES,
                index=2,
                help="Nombre maximal d'années de paiement des primes annuelles (en début d'année).",
            )
        with col2:
            n = st.selectbox(
                "Nombre maximal de rentes (n)",
                N_RENTES,
                index=2,
                help="Durée maximale pendant laquelle la rente est versée (en fin d'année).",
            )
            m_prime = st.selectbox(
                "Différé de la rente (m')",
                M_DIFFERES,
                index=2,
                help="Nombre d'années d'attente avant le premier versement de rente.",
            )
            i = st.selectbox(
                "Taux technique (i)",
                TAUX,
                index=2,
                format_func=lambda v: f"{v:.1%}",
                help="Taux d'actualisation annuel.",
            )
        with col3:
            A = st.selectbox(
                "Montant annuel de la rente (A)",
                MONTANTS_A,
                index=4,
                help="Montant annuel de la rente versée en fin d'année.",
            )
            t = st.number_input(
                "Instant d'observation de la réserve (t)",
                min_value=0,
                max_value=80,
                value=1,
                step=1,
                help="Instant entier (en années depuis la souscription) auquel la réserve prospective est évaluée.",
            )
            seed = st.number_input(
                "Graine aléatoire",
                min_value=0,
                max_value=9999,
                value=42,
                step=1,
                help="Graine pour reproduire le tirage aléatoire des N contrats.",
            )

        generation = generation_outil(x)
        st.caption(
            f"Génération retenue pour l'assuré : **{generation}** "
            f"(année en cours moins x, plafonnée à {GENERATION_MAX} selon la table TGF05)."
        )

        with st.expander("Réglage avancé des modèles ML (optionnel)"):
            c1, c2, c3, c4 = st.columns(4)
            n_estimators = c1.slider("n_estimators (RF / GB)", 20, 250, 120, step=10)
            max_depth = c2.slider("max_depth (RF / GB)", 2, 15, 10, step=1)
            learning_rate = c3.select_slider("learning_rate (GB)", options=[0.01, 0.03, 0.06, 0.1, 0.15], value=0.06)
            ridge_alpha = c4.select_slider("alpha (Ridge)", options=[0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)

        if st.button("Calculer et entraîner les modèles", type="primary"):
            with st.spinner("Génération du dataset et entraînement des modèles en cours..."):
                df_calc, res_calc = construire_modeles(
                    int(taille_n),
                    int(seed),
                    int(n_estimators),
                    int(max_depth),
                    float(learning_rate),
                    float(ridge_alpha),
                )
            st.session_state["calcul_fait"] = True
            st.session_state["df"] = df_calc
            st.session_state["resultats_ml"] = res_calc
            st.session_state["hyperparams"] = {
                "n_estimators": int(n_estimators),
                "max_depth": int(max_depth),
                "learning_rate": float(learning_rate),
                "ridge_alpha": float(ridge_alpha),
                "seed": int(seed),
            }

    if not st.session_state.get("calcul_fait"):
        return

    df = st.session_state["df"]
    resultats_ml = st.session_state["resultats_ml"]
    hp = st.session_state["hyperparams"]

    actu = {
        "prime_unique": prime_unique(table, x, n, i, A, m_prime, generation),
        "prime_annuelle": prime_annuelle(table, x, m, n, i, A, m_prime, generation),
        "provision": provision(table, x, m, n, i, A, m_prime, generation, int(t)),
    }
    params_contrat = {
        "x": x,
        "m": m,
        "n": n,
        "i": i,
        "A": A,
        "m_prime": m_prime,
        "generation": generation,
        "t": int(t),
    }
    preds = predire_avec_ml(resultats_ml, params_contrat)

    st.markdown("")
    noms = {
        "prime_unique": "Prime unique",
        "prime_annuelle": "Prime annuelle",
        "provision": f"Réserve (t={int(t)})",
    }

    tab1, tab2, tab3, tab4 = st.tabs([
        "Comparaison Actuariel vs ML",
        "Paramètres & scores ML",
        "Courbe d'apprentissage",
        "Dataset généré",
    ])

    with tab1:
        st.markdown(
            "Ce tableau met face à face les montants issus des formules actuarielles et ceux estimés par chaque "
            "modèle de Machine Learning pour le contrat choisi. \n" \
            "- La **prime unique** correspond au versement initial en une fois. \n" \
            "- La **prime annuelle** correspond à la cotisation versée chaque année pendant *m* ans. \n"
            "- La **réserve** correspond au montant mis de côté à l'instant *t* pour faire face aux engagements futurs. \n" \
            "- La colonne **Écart** calcule simplement `ML − Actuariel`."
        )
        lignes = []
        for modele in next(iter(preds.values())):
            ligne = {"Modèle ML": modele}
            for cible, libelle in noms.items():
                ligne[f"{libelle} (Actu)"] = round(actu[cible], 2)
                ligne[f"{libelle} (ML)"] = round(preds[cible][modele], 2)
                ligne[f"{libelle} (Écart)"] = round(preds[cible][modele] - actu[cible], 2)
            lignes.append(ligne)
        st.dataframe(pd.DataFrame(lignes), use_container_width=True)

    with tab2:
        st.markdown(
            "Vous retrouvez ici la configuration retenue pour chaque algorithme ainsi que leurs performances : \n"
            "- **MAE** et **RMSE** mesurent l'erreur moyenne en unités de rente *A* (plus ces valeurs sont basses, plus les prédictions sont précises). \n" \
            "- Le **R²** (sur l'échantillon de test et en validation croisée) indique la part de variabilité bien expliquée par le modèle (un score proche de 1 traduit un meilleur ajustement)."
        )
        if len(df) < 8:
            st.info("Dataset trop petit (N < 8) : pas de découpage train/test, les scores ne sont pas calculés.")

        premier_cible = next(iter(resultats_ml))
        df_params = pd.DataFrame(
            [{"Modèle ML": m_nom, "Hyperparamètres": p} for m_nom, p in resultats_ml[premier_cible]["params"].items()]
        )
        st.markdown("**Hyperparamètres utilisés**")
        st.dataframe(df_params, use_container_width=True)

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
                        "R² (test)": s["R2_test"],
                        "R² (CV)": s["R2_CV"],
                    }
                )
        st.markdown("**Scores d'évaluation**")
        st.dataframe(pd.DataFrame(scores).round(4), use_container_width=True)

    with tab3:
        st.markdown(
            "Ce graphique permet d'observer l'évolution de l'erreur (**RMSE**) sur l'apprentissage et sur la "
            "validation à mesure que le nombre de contrats d'entraînement augmente. Il aide à vérifier si le modèle "
            "généralise bien ou s'il surapprend sur un échantillon limité."
        )
        if len(df) < 8:
            st.info("Augmentez la taille du dataset (N ≥ 8) pour afficher la courbe d'apprentissage.")
        else:
            c_lc1, c_lc2 = st.columns(2)
            cible_lc = c_lc1.selectbox(
                "Cible",
                ["prime_unique", "prime_annuelle", "provision"],
                format_func=lambda k: noms[k],
                key="lc_cible",
            )
            modele_lc = c_lc2.selectbox(
                "Modèle",
                list(resultats_ml[cible_lc]["modeles"].keys()),
                key="lc_modele",
            )
            tailles, rmse_train, rmse_val = calculer_courbe_apprentissage(
                df,
                cible=cible_lc,
                nom_modele=modele_lc,
                n_estimators=hp["n_estimators"],
                max_depth=hp["max_depth"],
                learning_rate=hp["learning_rate"],
                ridge_alpha=hp["ridge_alpha"],
                seed=hp["seed"],
            )
            fig, ax = plt.subplots(figsize=(6.8, 3.4))
            ax.plot(tailles, rmse_train, marker="o", label="Train RMSE")
            ax.plot(tailles, rmse_val, marker="s", label="Validation RMSE")
            ax.set_xlabel("Taille d'entraînement")
            ax.set_ylabel("RMSE")
            ax.set_title(f"Courbe d'apprentissage — {modele_lc} ({noms[cible_lc]})")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with tab4:
        st.markdown(
            "Cet onglet résume le jeu de données simulé à la volée à partir des paramètres autorisés du contrat "
            "et de la table de mortalité TGF05 : les statistiques descriptives donnent un aperçu de la dispersion "
            "des variables et des grandeurs actuarielles, suivies des premières lignes générées."
        )
        st.markdown("**Statistiques descriptives**")
        st.dataframe(resumer_dataset(df).round(2), use_container_width=True)
        st.markdown("**Aperçu du dataset**")
        st.dataframe(df.head(30), use_container_width=True)


main()