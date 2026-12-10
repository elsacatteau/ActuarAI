import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Valeurs possibles des paramètres du cahier des charges
AGES_DISPONIBLES = [20, 30, 40, 50, 60]
M_PRIMES_DISPONIBLES = [1, 5, 10, 20, 30, 40]
M_DIFFERE_DISPONIBLES = [0, 1, 5, 10, 20, 30, 40]
N_RENTES_DISPONIBLES = [1, 5, 10, 20, 30, 40]
TAUX_DISPONIBLES = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025]
MONTANTS_A_DISPONIBLES = [50, 100, 200, 400, 800, 1000, 2000]
AGE_MAX = 120

st.set_page_config(page_title="Rente viagère", layout="wide")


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
        .block-container { padding-top: 2.5rem !important; max-width: 1180px !important; }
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
            padding: 1.9rem 2.4rem;
            margin-bottom: 1.75rem;
        }
        .hero-banner h1 {
            margin: 0 !important;
            padding: 0 !important;
            font-size: 2.1rem;
            line-height: 1.1;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #ffffff !important;
        }
        .hero-banner p {
            margin: 0.7rem 0 0 0;
            max-width: 48rem;
            font-size: 1rem;
            line-height: 1.5;
            color: #c9cef0 !important;
        }

        .section-bubble {
            font-family: var(--police-titre);
            color: var(--nuit);
            font-weight: 800;
            font-size: 1.85rem;
            letter-spacing: -0.02em;
            margin: 0.2rem 0 1rem 0;
        }

        [data-testid="stWidgetLabel"] p {
            color: var(--encre-douce);
            font-weight: 600;
            font-size: 0.95rem;
        }
        div[data-baseweb="input"], div[data-baseweb="base-input"] { border-radius: 10px !important; }
        div[data-baseweb="input"]:focus-within {
            border-color: var(--framboise) !important;
            box-shadow: 0 0 0 1px var(--framboise);
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff;
            border-color: var(--trait) !important;
            border-radius: 14px !important;
        }

        div.stButton > button[kind="primary"],
        div.stDownloadButton > button[kind="primary"] {
            background-color: var(--framboise) !important;
            border: none !important;
            color: #ffffff !important;
            border-radius: 999px !important;
            padding: 0.65rem 2rem !important;
            font-weight: 600 !important;
            font-size: 1rem !important;
            transition: background-color 0.15s ease;
        }
        div.stButton > button[kind="primary"] p,
        div.stDownloadButton > button[kind="primary"] p { color: #ffffff !important; }
        div.stButton > button[kind="primary"]:hover,
        div.stDownloadButton > button[kind="primary"]:hover { background-color: var(--framboise-fonce) !important; }
        div.stButton > button[kind="primary"]:focus-visible,
        div.stDownloadButton > button[kind="primary"]:focus-visible { outline: 3px solid var(--nuit); outline-offset: 2px; }

        div[data-baseweb="tab-list"] { gap: 0.5rem; }
        button[data-baseweb="tab"] p {
            font-weight: 600;
            font-size: 1rem;
            color: var(--encre-douce);
        }
        button[data-baseweb="tab"][aria-selected="true"] p { color: var(--nuit); }
        div[data-baseweb="tab-highlight"] { background-color: var(--framboise) !important; height: 3px !important; }
        div[data-baseweb="tab-border"] { background-color: var(--trait) !important; }

        div[data-testid="stMetric"] {
            background: #ffffff !important;
            border: 1px solid var(--trait) !important;
            border-left: 6px solid var(--nuit) !important;
            border-radius: 14px !important;
            padding: 18px 22px !important;
        }
        [data-testid="stColumn"]:nth-child(2) div[data-testid="stMetric"],
        [data-testid="column"]:nth-child(2) div[data-testid="stMetric"] {
            border-left-color: var(--framboise) !important;
        }
        [data-testid="stColumn"]:nth-child(3) div[data-testid="stMetric"],
        [data-testid="column"]:nth-child(3) div[data-testid="stMetric"] {
            border-left-color: var(--turquoise) !important;
        }
        [data-testid="stColumn"]:nth-child(4) div[data-testid="stMetric"],
        [data-testid="column"]:nth-child(4) div[data-testid="stMetric"] {
            border-left-color: #6366f1 !important;
        }
        div[data-testid="stMetricLabel"] p {
            color: var(--encre-douce) !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
        }
        div[data-testid="stMetricValue"] div {
            font-family: var(--police-titre) !important;
            color: var(--nuit) !important;
            font-size: 1.9rem !important;
            font-weight: 800 !important;
            font-variant-numeric: tabular-nums;
        }

        div[data-testid="stDataFrame"] {
            border: 1px solid var(--trait);
            border-radius: 12px;
            overflow: hidden;
        }
        </style>

        <div class="hero-banner">
            <div>
                <h1>Rente viagère temporaire et différée</h1>
                <p> Calcul actuariel (TGF05) et estimation par Machine Learning</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def eur(x, d=2):
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",") + " €"


@st.cache_data
def charger_table_tgf05(chemin_csv="tgf05.csv"):
    """Charge la table TGF05 et construit un index rapide (generation, age) -> lx."""
    try:
        df_table = pd.read_csv(chemin_csv, sep=";")
        df_table["age"] = df_table["age"].astype(int)
        df_table["generation"] = df_table["generation"].astype(int)
        df_table["lx"] = df_table["lx"].astype(float)
        lookup_lx = {
            (int(row.generation), int(row.age)): float(row.lx)
            for row in df_table.itertuples(index=False)
        }
        return df_table, lookup_lx
    except FileNotFoundError:
        return None, {}


def probabilite_survie(age_debut, duree, generation, lookup_lx=None):
    """Calcule _duree p_{age_debut} pour une génération donnée."""
    if duree <= 0:
        return 1.0
    if age_debut + duree >= AGE_MAX:
        return 0.0

    if lookup_lx:
        lx_0 = lookup_lx.get((int(generation), int(age_debut)))
        lx_k = lookup_lx.get((int(generation), int(age_debut + duree)))
        if lx_0 is not None and lx_k is not None and lx_0 > 0.0:
            return float(lx_k / lx_0)
        return 0.0

    # Approximation paramétrique générationnelle de secours si le CSV TGF05 est absent
    effet_generation = np.clip((generation - 1980) * 0.0008, -0.02, 0.03)
    taux_base = 0.0004 + np.exp(0.088 * (np.arange(duree) + age_debut) - 9.8)
    taux_ajuste = np.clip(taux_base * (1.0 - effet_generation), 1e-6, 0.95)
    return float(np.prod(1.0 - taux_ajuste))


def calculer_prime_unique(x, n, i, A, m_prime, generation, lookup_lx=None):
    """Calcule la prime unique d'une rente temporaire (n) et différée (m') à terme échu."""
    v = 1.0 / (1.0 + i)
    actualisation_survie = 0.0
    for k in range(m_prime + 1, m_prime + n + 1):
        px = probabilite_survie(x, k, generation, lookup_lx)
        actualisation_survie += (v ** k) * px
    return float(A * actualisation_survie)


def calculer_prime_annuelle(x, m, n, i, A, m_prime, generation, lookup_lx=None, prime_unique=None):
    """Calcule la prime annuelle constante payable en début d'année sur m années."""
    if prime_unique is None:
        prime_unique = calculer_prime_unique(x, n, i, A, m_prime, generation, lookup_lx)
    v = 1.0 / (1.0 + i)
    facteur_primes = sum(
        (v ** j) * probabilite_survie(x, j, generation, lookup_lx)
        for j in range(m)
    )
    if facteur_primes <= 0:
        return float(prime_unique)
    return float(prime_unique / facteur_primes)


def calculer_provision_prospective(x, m, n, i, A, m_prime, generation, t, lookup_lx=None, prime_annuelle=None):
    """Calcule la provision mathématique prospective à l'instant t (en années)."""
    t = max(0, int(t))
    age_t = x + t
    if age_t >= AGE_MAX:
        return 0.0

    v = 1.0 / (1.0 + i)
    if prime_annuelle is None:
        prime_annuelle = calculer_prime_annuelle(x, m, n, i, A, m_prime, generation, lookup_lx)

    debut_prestations = max(t + 1, m_prime + 1)
    fin_prestations = m_prime + n
    va_prestations_futures = 0.0
    if debut_prestations <= fin_prestations:
        for k in range(debut_prestations, fin_prestations + 1):
            duree_restante = k - t
            px_futur = probabilite_survie(age_t, duree_restante, generation, lookup_lx)
            va_prestations_futures += (v ** duree_restante) * px_futur
    va_prestations_futures *= A

    va_primes_futures = 0.0
    if t < m:
        for j in range(t, m):
            duree_prime = j - t
            px_prime = probabilite_survie(age_t, duree_prime, generation, lookup_lx)
            va_primes_futures += (v ** duree_prime) * px_prime
        va_primes_futures *= prime_annuelle

    return float(va_prestations_futures - va_primes_futures)


def generer_dataset(taille_n, seed=42, lookup_lx=None, annee_reference=2026):
    """Génère un jeu de données de taille taille_n avec primes et provision à t=1."""
    rng = np.random.default_rng(seed)
    lignes = []

    for _ in range(taille_n):
        x = int(rng.choice(AGES_DISPONIBLES))
        m = int(rng.choice(M_PRIMES_DISPONIBLES))
        m_prime = int(rng.choice(M_DIFFERE_DISPONIBLES))
        n = int(rng.choice(N_RENTES_DISPONIBLES))
        i = float(rng.choice(TAUX_DISPONIBLES))
        A = int(rng.choice(MONTANTS_A_DISPONIBLES))

        # Génération cohérente avec l'âge et l'année de référence
        generation = int(annee_reference - x + rng.integers(-5, 6))

        p_unique = calculer_prime_unique(x, n, i, A, m_prime, generation, lookup_lx)
        p_annuelle = calculer_prime_annuelle(
            x, m, n, i, A, m_prime, generation, lookup_lx, prime_unique=p_unique
        )
        provision_t1 = calculer_provision_prospective(
            x, m, n, i, A, m_prime, generation, t=1, lookup_lx=lookup_lx, prime_annuelle=p_annuelle
        )

        lignes.append({
            "x": x,
            "m": m,
            "n": n,
            "i": i,
            "A": A,
            "m_prime": m_prime,
            "generation": generation,
            "prime_unique": p_unique,
            "prime_annuelle": p_annuelle,
            "provision_t1": provision_t1,
        })

    return pd.DataFrame(lignes)


def preparer_features(df):
    """Construit la matrice des variables explicatives avec quelques ratios utiles."""
    X = df[["x", "m", "n", "i", "A", "m_prime", "generation"]].copy()
    X["horizon_total"] = X["m_prime"] + X["n"]
    X["ratio_m_n"] = X["m"] / np.maximum(X["n"], 1)
    return X


def entrainer_modeles(df):
    """Entraîne Random Forest et Gradient Boosting pour chaque cible actuarielle."""
    X = preparer_features(df)
    cibles = ["prime_unique", "prime_annuelle", "provision_t1"]
    resultats = {}

    # Adaptation du découpage si le dataset est très petit (ex. N < 20)
    n_samples = len(df)
    test_size = 0.25 if n_samples >= 12 else max(1, int(np.floor(0.2 * n_samples)))
    n_splits = min(5, max(2, n_samples // 2))

    for cible in cibles:
        y = df[cible].values
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

        modeles_bruts = {
            "Random Forest": Pipeline([
                ("scaler", StandardScaler()),
                ("reg", RandomForestRegressor(
                    n_estimators=120,
                    max_depth=10,
                    n_jobs=-1,
                    random_state=42
                ))
            ]),
            "Gradient Boosting": Pipeline([
                ("scaler", StandardScaler()),
                ("reg", GradientBoostingRegressor(
                    n_estimators=120,
                    learning_rate=0.06,
                    max_depth=3,
                    random_state=42
                ))
            ]),
        }

        scores_cible = {}
        modeles_ajustes = {}

        for nom_modele, pipe in modeles_bruts.items():
            pipe.fit(X_train, y_train)
            preds_test = pipe.predict(X_test)

            mae = float(mean_absolute_error(y_test, preds_test))
            rmse = float(np.sqrt(mean_squared_error(y_test, preds_test)))
            r2 = float(r2_score(y_test, preds_test)) if len(y_test) >= 2 else np.nan

            if n_samples >= 4:
                kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
                cv_r2 = float(np.mean(cross_val_score(pipe, X, y, cv=kf, scoring="r2")))
            else:
                cv_r2 = np.nan

            # Réentraînement sur l'ensemble complet pour la prédiction finale
            pipe.fit(X, y)
            modeles_ajustes[nom_modele] = pipe
            scores_cible[nom_modele] = {
                "MAE": mae,
                "RMSE": rmse,
                "R2_test": r2,
                "R2_CV": cv_r2,
            }

        resultats[cible] = {
            "modeles": modeles_ajustes,
            "scores": scores_cible,
        }

    return resultats


def predire_avec_ml(resultats_ml, params_contrat, annee_reference=2026):
    """Prédit prime unique, prime annuelle et provision à t=1 avec les modèles ML."""
    gen = int(annee_reference - params_contrat["x"])
    ligne = pd.DataFrame([{
        "x": params_contrat["x"],
        "m": params_contrat["m"],
        "n": params_contrat["n"],
        "i": params_contrat["i"],
        "A": params_contrat["A"],
        "m_prime": params_contrat["m_prime"],
        "generation": gen,
    }])
    X_pred = preparer_features(ligne)

    predictions = {}
    for cible in ["prime_unique", "prime_annuelle", "provision_t1"]:
        predictions[cible] = {}
        for nom_modele, pipe in resultats_ml[cible]["modeles"].items():
            predictions[cible][nom_modele] = float(pipe.predict(X_pred)[0])
    return predictions


def afficher_interface():
    """Configure et affiche l'interface Streamlit."""
    appliquer_style_web()
    st.markdown('<div class="section-bubble">Paramètres du contrat et du dataset</div>', unsafe_allow_html=True)

    df_table, lookup_lx = charger_table_tgf05("tgf05.csv")
    if df_table is None:
        st.info("Fichier `tgf05.csv` non trouvé : utilisation d'une table générationnelle de secours.")

    with st.container(border=True):
        st.subheader("Paramètres d'entrée")
        col1, col2, col3 = st.columns(3)
        with col1:
            taille_n = st.slider("Taille du dataset N", min_value=5, max_value=200, value=120, step=5)
            x = st.selectbox("Âge x", AGES_DISPONIBLES, index=1)
            m = st.selectbox("Nombre de primes m", M_PRIMES_DISPONIBLES, index=2)
        with col2:
            n = st.selectbox("Nombre de rentes n", N_RENTES_DISPONIBLES, index=2)
            m_prime = st.selectbox("Différé m'", M_DIFFERE_DISPONIBLES, index=2)
            i = st.selectbox("Taux technique i", TAUX_DISPONIBLES, index=2)
        with col3:
            A = st.selectbox("Montant annuel de rente A", MONTANTS_A_DISPONIBLES, index=4)
            t_prov = st.number_input("Instant t de provision (années)", min_value=0, max_value=80, value=1, step=1)
            seed = st.number_input("Graine aléatoire", min_value=0, max_value=9999, value=42, step=1)

        if st.button("Calculer et entraîner les modèles", type="primary"):
            with st.spinner("Génération du dataset, entraînement des modèles ML et calculs actuariels en cours..."):
                generation = 2026 - x
                df_dataset = generer_dataset(taille_n=taille_n, seed=int(seed), lookup_lx=lookup_lx)
                resultats_ml = entrainer_modeles(df_dataset)

                actu_unique = calculer_prime_unique(x, n, i, A, m_prime, generation, lookup_lx)
                actu_annuelle = calculer_prime_annuelle(
                    x, m, n, i, A, m_prime, generation, lookup_lx, prime_unique=actu_unique
                )
                actu_prov_t = calculer_provision_prospective(
                    x, m, n, i, A, m_prime, generation, t=int(t_prov), lookup_lx=lookup_lx, prime_annuelle=actu_annuelle
                )

                params_contrat = {"x": x, "m": m, "n": n, "i": i, "A": A, "m_prime": m_prime}
                preds_ml = predire_avec_ml(resultats_ml, params_contrat)

            st.session_state["derniers_resultats"] = {
                "taille_n": taille_n,
                "t_prov": int(t_prov),
                "df_dataset": df_dataset,
                "resultats_ml": resultats_ml,
                "actu_unique": actu_unique,
                "actu_annuelle": actu_annuelle,
                "actu_prov_t": actu_prov_t,
                "preds_ml": preds_ml,
            }

    if "derniers_resultats" not in st.session_state:
        return

    res = st.session_state["derniers_resultats"]
    actu_unique = res["actu_unique"]
    actu_annuelle = res["actu_annuelle"]
    actu_prov_t = res["actu_prov_t"]
    preds_ml = res["preds_ml"]
    resultats_ml = res["resultats_ml"]
    df_dataset = res["df_dataset"]
    t_prov_aff = res["t_prov"]
    taille_n_aff = res["taille_n"]

    st.markdown("")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Prime unique (Actu)", eur(actu_unique))
    m2.metric("Prime annuelle (Actu)", eur(actu_annuelle))
    m3.metric(f"Provision t={t_prov_aff} (Actu)", eur(actu_prov_t))
    m4.metric("Taille dataset N", f"{taille_n_aff}")

    st.markdown("")
    tab1, tab2, tab3 = st.tabs([
        "Comparaison Actuariel vs ML",
        "Scores des modèles",
        "Dataset généré",
    ])

    with tab1:
        lignes_comparaison = []
        for modele in ["Random Forest", "Gradient Boosting"]:
            ml_u = preds_ml["prime_unique"][modele]
            ml_a = preds_ml["prime_annuelle"][modele]
            ml_p = preds_ml["provision_t1"][modele]
            lignes_comparaison.append({
                "Modèle ML": modele,
                "Prime unique (Actu)": round(actu_unique, 4),
                "Prime unique (ML)": round(ml_u, 4),
                "Écart prime unique": round(ml_u - actu_unique, 4),
                "Prime annuelle (Actu)": round(actu_annuelle, 4),
                "Prime annuelle (ML)": round(ml_a, 4),
                "Écart prime annuelle": round(ml_a - actu_annuelle, 4),
                f"Provision t={t_prov_aff} (Actu)": round(actu_prov_t, 4),
                "Provision (ML)": round(ml_p, 4),
                "Écart provision": round(ml_p - actu_prov_t, 4),
            })
        st.dataframe(pd.DataFrame(lignes_comparaison), use_container_width=True)

    with tab2:
        lignes_scores = []
        for cible, info in resultats_ml.items():
            for modele, metriques in info["scores"].items():
                lignes_scores.append({
                    "Cible": cible,
                    "Modèle": modele,
                    "MAE": round(metriques["MAE"], 4),
                    "RMSE": round(metriques["RMSE"], 4),
                    "R2 (test)": round(metriques["R2_test"], 4) if pd.notna(metriques["R2_test"]) else None,
                    "R2 (CV)": round(metriques["R2_CV"], 4) if pd.notna(metriques["R2_CV"]) else None,
                })
        st.dataframe(pd.DataFrame(lignes_scores), use_container_width=True)

    with tab3:
        st.dataframe(df_dataset, use_container_width=True)

afficher_interface()
