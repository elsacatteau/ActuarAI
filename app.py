"""Interface Streamlit : prix et réserves actuariels vs Machine Learning.

Lancement :  streamlit run app.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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

CHEMIN_RESULTATS_HP = Path(__file__).with_name("resultats_hyperparametres.csv")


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
                <p>Calcul actuariel sous table TGF05 et estimation par Machine Learning (Random Forest, Gradient Boosting et Ridge polynomial)</p>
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


# Palette reprise de l'interface pour garder des graphiques cohérents avec le reste.
NUIT = "#1b1f4b"
FRAMBOISE = "#c41e78"
TURQUOISE = "#0f8f82"
ENCRE_DOUCE = "#4b5278"
TRAIT = "#d9def0"


def _habiller_axe(ax):
    """Allège les axes pour un rendu lisible dans l'interface."""
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    for cote in ("left", "bottom"):
        ax.spines[cote].set_color(TRAIT)
    ax.tick_params(colors=ENCRE_DOUCE, labelsize=8)
    ax.set_facecolor("white")


def _histogramme(ax, valeurs, titre, couleur, log=False, ligne_zero=False):
    """Histogramme d'une grandeur ; échelle log10 optionnelle pour les montants très dispersés."""
    valeurs = np.asarray(valeurs, dtype=float)
    if log:
        valeurs = valeurs[valeurs > 0]
        if valeurs.size == 0:
            ax.set_visible(False)
            return
        donnees = np.log10(valeurs)
        nb_bins = int(min(20, max(5, round(np.sqrt(valeurs.size) * 1.6))))
        ax.hist(donnees, bins=nb_bins, color=couleur, alpha=0.9, edgecolor="white", linewidth=0.6)
        bornes = list(range(int(np.floor(donnees.min())), int(np.ceil(donnees.max())) + 1))
        ax.set_xticks(bornes)
        ax.set_xticklabels([f"{10 ** b:,.0f}".replace(",", " ") for b in bornes])
        ax.set_xlabel("montant en € (échelle logarithmique)", fontsize=8, color=ENCRE_DOUCE)
    else:
        nb_bins = int(min(24, max(5, round(np.sqrt(valeurs.size) * 1.6))))
        ax.hist(valeurs, bins=nb_bins, color=couleur, alpha=0.9, edgecolor="white", linewidth=0.6)
        if ligne_zero:
            ax.axvline(0, color=NUIT, linestyle="--", linewidth=1)
        ax.set_xlabel("montant en €", fontsize=8, color=ENCRE_DOUCE)
    ax.set_title(titre, fontsize=10.5, fontweight="bold", color=NUIT, pad=8)
    ax.set_ylabel("nombre de contrats", fontsize=8, color=ENCRE_DOUCE)
    _habiller_axe(ax)


def figure_distributions(df):
    """Distribution des trois grandeurs actuarielles calculées."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.1))
    _histogramme(axes[0], df["prime_unique"], "Prime unique", FRAMBOISE, log=True)
    _histogramme(axes[1], df["prime_annuelle"], "Prime annuelle", TURQUOISE, log=True)
    _histogramme(axes[2], df["provision"], "Réserve", NUIT, ligne_zero=True)
    fig.tight_layout()
    return fig


def figure_parametres(df):
    """Répartition des paramètres tirés au hasard dans le dataset."""
    specifications = [
        ("x", "Âge de l'assuré (x)", lambda v: f"{int(v)}"),
        ("m", "Nombre de primes (m)", lambda v: f"{int(v)}"),
        ("m_prime", "Différé de la rente (m')", lambda v: f"{int(v)}"),
        ("n", "Nombre de rentes (n)", lambda v: f"{int(v)}"),
        ("i", "Taux technique (i)", lambda v: f"{v * 100:.1f}%"),
        ("A", "Montant de la rente (A)", lambda v: f"{int(v)}"),
    ]
    couleurs = [NUIT, FRAMBOISE, TURQUOISE]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.4))
    for position, (ax, (colonne, titre, formater)) in enumerate(zip(axes.ravel(), specifications)):
        valeurs = sorted(df[colonne].unique())
        compte = df[colonne].value_counts().reindex(valeurs).fillna(0)
        ax.bar([formater(v) for v in valeurs], compte.values, color=couleurs[position % 3], width=0.72)
        ax.set_title(titre, fontsize=10.5, fontweight="bold", color=NUIT, pad=8)
        ax.set_ylabel("nombre de contrats", fontsize=8, color=ENCRE_DOUCE)
        if len(valeurs) > 5:
            ax.tick_params(axis="x", rotation=45)
        _habiller_axe(ax)
    fig.tight_layout()
    return fig


def figure_relations(df):
    """Deux relations clés : effet de n et A sur la prime, et réserve selon l'instant t."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))

    ax = axes[0]
    nuage = ax.scatter(
        df["n"], df["prime_unique"], c=df["A"], cmap="viridis",
        s=26, alpha=0.85, edgecolor="white", linewidth=0.4,
    )
    fig.colorbar(nuage, ax=ax, label="A (€)")
    if (df["prime_unique"] > 0).all():
        ax.set_yscale("log")
        libelle_y = "prime unique en € (échelle log)"
    else:
        libelle_y = "prime unique en €"
    ax.set_xlabel("nombre de rentes n", fontsize=8, color=ENCRE_DOUCE)
    ax.set_ylabel(libelle_y, fontsize=8, color=ENCRE_DOUCE)
    ax.set_title("Prime unique selon n et A", fontsize=10.5, fontweight="bold", color=NUIT, pad=8)
    _habiller_axe(ax)

    ax = axes[1]
    negative = df["provision"] < 0
    ax.scatter(df.loc[~negative, "t"], df.loc[~negative, "provision"], color=TURQUOISE,
               s=26, alpha=0.8, label="réserve ≥ 0", edgecolor="white", linewidth=0.4)
    ax.scatter(df.loc[negative, "t"], df.loc[negative, "provision"], color=FRAMBOISE,
               s=26, alpha=0.9, label="réserve < 0", edgecolor="white", linewidth=0.4)
    ax.axhline(0, color=NUIT, linestyle="--", linewidth=1)
    ax.set_xlabel("instant d'observation t", fontsize=8, color=ENCRE_DOUCE)
    ax.set_ylabel("réserve en €", fontsize=8, color=ENCRE_DOUCE)
    ax.set_title("Réserve selon l'instant t", fontsize=10.5, fontweight="bold", color=NUIT, pad=8)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    _habiller_axe(ax)

    fig.tight_layout()
    return fig


def figure_correlations(df):
    """Matrice de corrélation de Pearson entre paramètres et grandeurs actuarielles."""
    colonnes = [
        "x", "m", "n", "m_prime", "i", "A", "generation", "t",
        "prime_unique", "prime_annuelle", "provision",
    ]
    corr = df[colonnes].corr()
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    image = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(colonnes)))
    ax.set_xticklabels(colonnes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(colonnes)))
    ax.set_yticklabels(colonnes, fontsize=8)
    for ligne in range(len(colonnes)):
        for colonne in range(len(colonnes)):
            valeur = corr.values[ligne, colonne]
            if not np.isnan(valeur):
                ax.text(colonne, ligne, f"{valeur:.2f}", ha="center", va="center", fontsize=6.2,
                        color="white" if abs(valeur) > 0.55 else NUIT)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Corrélations (Pearson)", fontsize=11, fontweight="bold", color=NUIT, pad=10)
    ax.tick_params(colors=ENCRE_DOUCE)
    fig.tight_layout()
    return fig


def _charger_resultats_hp() -> pd.DataFrame | None:
    """Charge le CSV de l'étude d'hyperparamètres, s'il est présent."""
    if not CHEMIN_RESULTATS_HP.exists():
        return None
    try:
        return pd.read_csv(CHEMIN_RESULTATS_HP, sep=";")
    except Exception:
        return None


GUIDE_ACTUARAI = r"""
**À quoi sert l'application ?** ActuarAI calcule le prix actuariel (**prime unique**, **prime annuelle**) et la **réserve prospective** d'une rente viagère temporaire et différée sous table de mortalité **TGF05**, puis compare ces montants aux prédictions de trois modèles de **Machine Learning** (**Random Forest**, **Gradient Boosting** et **Ridge polynomial**) entraînés sur un dataset simulé de $N$ contrats (de 1 à 200).

**Utiliser l'application pas à pas :**
1. Renseignez la **taille du dataset simulé ($N$)** (de 1 à 200) et les paramètres du contrat : âge $x$, nombre de primes $m$, différé $m'$, durée maximale de rente $n$, taux technique $i$, montant annuel de rente $A$, instant d'observation $t$ de la réserve (entre $1$ et $\max(m, m'+n)$), génération et graine aléatoire.
2. Si besoin, ajustez les réglages dans l'encart **Réglage avancé des modèles ML**.
3. Cliquez sur **Calculer et entraîner les modèles**, parcourez les 4 onglets (**Comparaison Actuariel vs ML**, **Paramètres & scores ML**, **Courbe d'apprentissage** et **Dataset généré**) et téléchargez les exports CSV si besoin.

**Modélisation actuarielle et Machine Learning :**
- **Actualisation et survie (TGF05) :** $v = \frac{1}{1+i}$ et ${}_kE_x = v^k \frac{l_{x+k}}{l_x}$ (table par génération).
- **Primes et réserve :** la rente $A$ est versée en fin d'année de $m'+1$ à $m'+n$, les primes sont payées en début d'année pendant $m$ ans, et la réserve prospective à l'instant $t$ vérifie $V_0 = 0$ (elle peut être négative selon les paramètres et s'annule une fois les engagements futurs éteints, c'est-à-dire à partir de $\max(m, m'+n)$, ou au décès de l'assuré).
- **Approche ML :** normalisation par $A$ (`ModelePrixSurA`), ajout des variables `horizon_total = m' + n` et `ratio_m_n = m / max(n, 1)`, et inclusion de $t$ uniquement pour la réserve.
"""


def afficher_guide_utilisateur():
    """Encart repliable : méthode de calcul et mode d'emploi résumé."""
    with st.expander("Guide utilisateur et méthodologie ActuarAI"):
        st.markdown(GUIDE_ACTUARAI)
        st.caption(
            "Le guide utilisateur complet, au format PDF, se télécharge avec le bouton situé "
            "sous la bannière."
        )


NOM_GUIDE_UTILISATEUR = "guide_utilisateur.pdf"

# Le guide peut être déposé à côté de app.py, dans un sous-dossier, ou dans le
# dossier depuis lequel Streamlit est lancé.
EMPLACEMENTS_GUIDE = (
    NOM_GUIDE_UTILISATEUR,
    "Guide_utilisateur.pdf",
    "guide/guide_utilisateur.pdf",
    "pdf/guide_utilisateur.pdf",
    "docs/guide_utilisateur.pdf",
)


def chercher_guide():
    """Renvoie le chemin du guide utilisateur, ou None s'il est introuvable."""
    dossiers = [Path(__file__).resolve().parent, Path.cwd()]
    for dossier in dossiers:
        for relatif in EMPLACEMENTS_GUIDE:
            chemin = dossier / relatif
            if chemin.is_file():
                return chemin
    return None


def proposer_guide():
    """Propose le guide utilisateur au téléchargement."""
    chemin = chercher_guide()
    if chemin is None:
        st.caption(
            "Guide utilisateur : déposez guide_utilisateur.pdf dans le même dossier que app.py "
            "pour le proposer au téléchargement."
        )
        return
    st.download_button(
        "Télécharger le guide utilisateur (PDF)",
        data=chemin.read_bytes(),
        file_name="guide_utilisateur_ActuarAI.pdf",
        mime="application/pdf",
        help=(
            "Guide complet de l'application : installation, paramètres du contrat, lecture des "
            "résultats, interprétation des scores et dépannage."
        ),
    )


def main():
    st.set_page_config(page_title="ActuarAI", layout="wide")
    appliquer_style_web()
    proposer_guide()
    afficher_guide_utilisateur()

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
            # La réserve n'est observée que sur la durée du contrat, comme dans le dataset généré
            # (t entier entre 1 et max(m, m' + n)). La borne suit donc les paramètres choisis.
            horizon_reserve = int(max(m, m_prime + n))
            cle_t = "instant_reserve_t"
            if cle_t not in st.session_state:
                st.session_state[cle_t] = 1
            # Si l'horizon diminue, on ramène t dans la plage autorisée avant de créer le widget.
            st.session_state[cle_t] = int(min(max(st.session_state[cle_t], 1), horizon_reserve))
            t = st.number_input(
                "Instant d'observation de la réserve (t)",
                min_value=1,
                max_value=horizon_reserve,
                step=1,
                key=cle_t,
                help=(
                    "Instant entier (en années depuis la souscription) auquel la réserve prospective est "
                    f"évaluée, entre 1 et {horizon_reserve} (max de m et m' + n), comme dans le dataset généré. "
                    "À la souscription (t = 0), la réserve prospective est nulle par le principe d'équivalence ; "
                    "l'outil commence donc à t = 1, comme le dataset."
                ),
            )
            seed = st.number_input(
                "Graine aléatoire",
                min_value=0,
                max_value=9999,
                value=42,
                step=1,
                help="Graine pour reproduire le tirage aléatoire des N contrats.",
            )

        gen_auto = generation_outil(x)
        gens_valides = table.generations_possibles(x)
        mode_gen = st.radio(
            "Génération de l'assuré",
            options=[
                "Automatique (année courante − x, plafonnée à 2005)",
                "Choisir manuellement parmi les générations valides",
            ],
            horizontal=True,
        )
        if mode_gen.startswith("Automatique"):
            generation = gen_auto
        else:
            idx_defaut = (
                gens_valides.index(gen_auto) if gen_auto in gens_valides else len(gens_valides) - 1
            )
            generation = st.selectbox("Génération (année de naissance)", gens_valides, index=idx_defaut)

        st.caption(
            f"Génération retenue pour le contrat : **{generation}** "
            f"(défaut auto : {gen_auto}, plafonné à {GENERATION_MAX} ; dans le dataset, la génération "
            f"est tirée parmi {len(gens_valides)} génération(s) compatibles avec l'âge x={x})."
        )

        with st.expander("Réglage avancé des modèles ML (optionnel)"):
            c1, c2, c3, c4 = st.columns(4)
            n_estimators = c1.slider("n_estimators (RF / GB)", 20, 250, 120, step=10)
            max_depth = c2.slider("max_depth (RF / GB)", 2, 15, 10, step=1)
            learning_rate = c3.select_slider("learning_rate (GB)", options=[0.01, 0.03, 0.06, 0.1, 0.15], value=0.06)
            ridge_alpha = c4.select_slider("alpha (Ridge polynomial)", options=[0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)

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
        df_comp = pd.DataFrame(lignes)
        st.dataframe(df_comp, use_container_width=True)
        st.download_button(
            "Télécharger le tableau comparatif (CSV)",
            data=df_comp.to_csv(index=False, sep=";").encode("utf-8"),
            file_name="comparaison_actuariel_ml.csv",
            mime="text/csv",
        )

    with tab2:
        st.markdown(
            "Vous retrouvez ici la configuration retenue pour chaque algorithme ainsi que leurs performances : \n"
            "- **MAE** et **RMSE** mesurent l'erreur en euros (plus ces valeurs sont basses, plus les prédictions sont précises). \n" \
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

        df_hp = _charger_resultats_hp()
        if df_hp is not None and not df_hp.empty:
            st.markdown("**Rappel de l'étude d'hyperparamètres (`resultats_hyperparametres.csv`)**")
            st.caption(
                "Réglages comparés sur N = 200 par validation croisée répétée : chaque score est une "
                "moyenne ± écart-type. Les valeurs par défaut du panneau avancé s'en inspirent."
            )
            st.dataframe(df_hp, use_container_width=True)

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
            "et de la table de mortalité TGF05 : distribution des grandeurs actuarielles, répartition des "
            "paramètres, relations entre variables et corrélations, puis statistiques descriptives et "
            "premières lignes générées."
        )

        if len(df) < 3:
            st.info("Augmentez la taille du dataset (N ≥ 3) pour afficher les graphiques d'étude.")
        else:
            st.markdown("**Distribution des grandeurs actuarielles**")
            figure = figure_distributions(df)
            st.pyplot(figure)
            plt.close(figure)
            negatifs = int((df["provision"] < 0).sum())
            if negatifs:
                st.caption(
                    f"La réserve est négative sur {negatifs} contrat(s) sur {len(df)} : c'est le cas lorsque "
                    "les primes restant à payer dépassent la rente encore due. La distribution des primes est "
                    "très asymétrique, d'où l'échelle logarithmique."
                )
            else:
                st.caption(
                    "Toutes les réserves sont positives ou nulles sur ce tirage. La distribution des primes "
                    "est très asymétrique, d'où l'échelle logarithmique."
                )

            st.markdown("**Répartition des paramètres du contrat**")
            figure = figure_parametres(df)
            st.pyplot(figure)
            plt.close(figure)
            st.caption(
                "Chaque paramètre est tiré uniformément dans la liste du cahier des charges : les effectifs "
                "varient donc autour de N divisé par le nombre de modalités."
            )

            st.markdown("**Relations entre variables**")
            figure = figure_relations(df)
            st.pyplot(figure)
            plt.close(figure)
            st.caption(
                "La prime unique croît avec la durée n et reste proportionnelle au montant A. La réserve "
                "prospective dépend de l'instant t et ne s'annule qu'une fois les engagements futurs éteints, "
                "c'est-à-dire à partir de max(m, m' + n) ou au décès de l'assuré ; selon les paramètres tirés, "
                "elle peut aussi être nulle ou négative à l'instant t observé."
            )

            st.markdown("**Matrice de corrélation**")
            if len(df) >= 5:
                figure = figure_correlations(df)
                st.pyplot(figure)
                plt.close(figure)
                st.caption(
                    "Pearson ne mesure que les relations linéaires : une corrélation proche de zéro n'exclut "
                    "pas une relation non linéaire forte, fréquente ici avec t, m' ou n. La corrélation entre "
                    "x et generation traduit surtout la disponibilité des âges dans la table TGF05."
                )
            else:
                st.caption("Trop peu de contrats pour une matrice de corrélation fiable.")

        st.markdown("**Statistiques descriptives**")
        st.dataframe(resumer_dataset(df).round(2), use_container_width=True)
        st.markdown("**Aperçu du dataset**")
        st.dataframe(df.head(30), use_container_width=True)
        st.download_button(
            "Télécharger le dataset généré (CSV)",
            data=df.to_csv(index=False, sep=";").encode("utf-8"),
            file_name=f"dataset_actuarai_N{len(df)}_seed{hp['seed']}.csv",
            mime="text/csv",
        )


main()