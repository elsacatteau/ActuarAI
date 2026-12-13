"""Interface Streamlit : prix et réserves actuariels vs Machine Learning.

Lancement :  streamlit run app.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np
import pandas as pd
import streamlit as st

from actuariat import (
    AGES_X,
    ANNEE_REFERENCE,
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
from ml import calculer_courbe_apprentissage, entrainer_modeles, predictions_croisees, predire_avec_ml

CHEMIN_RESULTATS_HP = Path(__file__).with_name("resultats_hyperparametres.csv")
CHEMIN_RESULTATS_N = Path(__file__).with_name("resultats_taille_dataset.csv")
NOM_GUIDE_UTILISATEUR = "Guide_utilisateur_ActuarAI.pdf"

# Réglages par défaut des modèles (compromis issu de l'étude d'hyperparamètres)
N_DEFAUT = 200
N_ESTIMATORS_DEFAUT = 200
MAX_DEPTH_DEFAUT = 10
LEARNING_RATE_DEFAUT = 0.06
ALPHA_DEFAUT = 1.0

# Noms affichés des trois grandeurs calculées
NOMS_GRANDEURS = {
    "prime_unique": "Prime unique",
    "prime_annuelle": "Prime annuelle",
    "provision": "Réserve",
}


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

        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid var(--trait);
            border-radius: 14px;
            padding: 0.9rem 1.1rem;
        }
        div[data-testid="stMetricValue"] { color: var(--nuit); font-family: var(--police-titre); font-weight: 800; }
        div[data-testid="stExpander"] { background: #ffffff; border-radius: 12px; }

        div[data-testid="stDataFrame"] {
            border: 1px solid var(--trait);
            border-radius: 12px;
            overflow: hidden;
        }
        </style>

        <div class="hero-banner">
            <div>
                <h1>ActuarAI — Rente viagère temporaire et différée</h1>
                <p>Estimez le prix et la réserve d'une rente viagère de deux façons : par le calcul actuariel (la référence) et par des modèles de Machine Learning, puis comparez les deux.</p>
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


@st.cache_data(show_spinner="Calcul des estimations...")
def calcul_predictions_croisees(df: pd.DataFrame, cible: str, modele: str, hp: dict):
    return predictions_croisees(
        df,
        cible,
        modele,
        n_estimators=hp["n_estimators"],
        max_depth=hp["max_depth"],
        learning_rate=hp["learning_rate"],
        ridge_alpha=hp["ridge_alpha"],
        seed=hp["seed"],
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






# ----------------------------------------------------------------------------------------------
# Petites fonctions d'affichage
# ----------------------------------------------------------------------------------------------
def euros(valeur: float) -> str:
    """Montant au format français : 7 182,60 €."""
    texte = f"{valeur:,.2f}".replace(",", " ").replace(".", ",")
    return f"{texte} €"


def pourcentage(valeur: float) -> str:
    return f"{valeur:+.1f} %".replace(".", ",")


def pluriel(nombre: int, singulier: str, pluriel_: str | None = None) -> str:
    return f"{nombre} {singulier if nombre <= 1 else (pluriel_ or singulier + 's')}"


def tableau(df: pd.DataFrame, hide_index: bool = True, **options):
    """Affiche un tableau sur toute la largeur (compatible anciennes et nouvelles versions de Streamlit)."""
    try:
        st.dataframe(df, width="stretch", hide_index=hide_index, **options)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=hide_index, **options)


def resume_contrat(x, generation, m, m_prime, n, i, A, t) -> str:
    """Phrase en français qui décrit le contrat choisi."""
    if m_prime == 0:
        debut = "dès la fin de la première année"
    else:
        debut = f"après {pluriel(m_prime, 'an')} d'attente, à partir de la fin de l'année {m_prime + 1}"
    montant = f"{A:,}".replace(",", " ")
    taux = f"{i * 100:.1f}".replace(".", ",")
    return (
        f"Un assuré de **{x} ans** (né en {generation}) paie **{pluriel(m, 'prime annuelle', 'primes annuelles')}**, "
        f"en début d'année, tant qu'il est en vie. Il reçoit ensuite **{montant} € par an** (en fin d'année), "
        f"{debut}, pendant **{pluriel(n, 'an')} au plus**, tant qu'il est en vie. "
        f"Taux technique : **{taux} %**. La réserve est observée à l'instant **t = {t}**."
    )


def fiabilite(r2_cv: float) -> str:
    """Traduit un R² en validation croisée en un mot compréhensible."""
    if not np.isfinite(r2_cv):
        return "—"
    if r2_cv >= 0.90:
        return "Très bonne"
    if r2_cv >= 0.75:
        return "Bonne"
    if r2_cv >= 0.50:
        return "Moyenne"
    return "Faible"


# ----------------------------------------------------------------------------------------------
# Graphiques supplémentaires
# ----------------------------------------------------------------------------------------------
COULEURS_MODELES = [FRAMBOISE, TURQUOISE, "#d99a00", "#6b4fbb"]


def figure_comparaison(actu: dict, preds: dict, libelles: dict):
    """Barres : valeur actuarielle (référence) à côté des estimations des modèles, pour chaque grandeur."""
    modeles = list(next(iter(preds.values())))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7))
    for ax, (cible, libelle) in zip(axes, libelles.items()):
        valeurs = [actu[cible]] + [preds[cible][m] for m in modeles]
        etiquettes = ["Actuariel\n(référence)"] + [m.replace(" ", "\n", 1) for m in modeles]
        couleurs = [NUIT] + COULEURS_MODELES[: len(modeles)]
        barres = ax.bar(etiquettes, valeurs, color=couleurs, width=0.7)
        ax.bar_label(barres, labels=[f"{v:,.0f}".replace(",", " ") for v in valeurs], fontsize=8, color=NUIT, padding=2)
        ax.axhline(actu[cible], color=NUIT, linestyle=":", linewidth=1)
        ax.axhline(0, color=TRAIT, linewidth=0.8)
        ax.margins(y=0.18)
        ax.set_title(libelle, fontsize=10.5, fontweight="bold", color=NUIT, pad=8)
        ax.set_ylabel("montant en €", fontsize=8, color=ENCRE_DOUCE)
        _habiller_axe(ax)
        ax.tick_params(axis="x", labelsize=7.5)
    fig.tight_layout()
    return fig


def figure_prediction(exact, estime, titre: str, log: bool):
    """Nuage « estimation en fonction de la valeur exacte » : plus c'est proche de la diagonale, mieux c'est."""
    exact = np.asarray(exact, dtype=float)
    estime = np.asarray(estime, dtype=float)
    if log:
        garde = (exact > 0) & (estime > 0)
        exact, estime = exact[garde], estime[garde]
    fig, ax = plt.subplots(figsize=(5.6, 4.3))
    ax.scatter(exact, estime, color=FRAMBOISE, s=26, alpha=0.8, edgecolor="white", linewidth=0.4,
               label="un contrat du dataset")
    borne_bas = float(min(exact.min(), estime.min()))
    borne_haut = float(max(exact.max(), estime.max()))
    ax.plot([borne_bas, borne_haut], [borne_bas, borne_haut], color=NUIT, linestyle="--", linewidth=1,
            label="estimation parfaite")
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
        suffixe = " (échelle logarithmique)"
    else:
        suffixe = ""
    # Graduations en nombres lisibles (10 000 plutôt que 10^4)
    lisible = FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " "))
    for axe in (ax.xaxis, ax.yaxis):
        axe.set_major_formatter(lisible)
        axe.set_minor_formatter(NullFormatter())
    ax.set_xlabel("valeur exacte (calcul actuariel), en €" + suffixe, fontsize=8, color=ENCRE_DOUCE)
    ax.set_ylabel("estimation du modèle, en €" + suffixe, fontsize=8, color=ENCRE_DOUCE)
    ax.set_title(titre, fontsize=10.5, fontweight="bold", color=NUIT, pad=8)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    _habiller_axe(ax)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------
# Étude d'hyperparamètres et de taille du dataset (fichiers CSV facultatifs)
# ----------------------------------------------------------------------------------------------
def _lire_csv(chemin: Path) -> pd.DataFrame | None:
    if not chemin.exists():
        return None
    try:
        return pd.read_csv(chemin, sep=";")
    except Exception:
        return None


def afficher_etude_hyperparametres():
    df_hp = _lire_csv(CHEMIN_RESULTATS_HP)
    if df_hp is None or df_hp.empty:
        return
    with st.expander("Comment les réglages des modèles ont-ils été choisis ?"):
        st.markdown(
            "Pour chaque modèle, plusieurs réglages ont été essayés automatiquement sur un dataset de **200 contrats**. "
            "Les 3/4 des contrats servent à choisir le réglage (par validation croisée répétée : le test est refait "
            "25 fois sur des découpages différents), le dernier quart est gardé de côté pour une vérification finale. "
            "Le **±** indique la stabilité du score : plus il est petit, plus le modèle est régulier. "
            "Les valeurs par défaut de l'outil sont un compromis entre ces réglages."
        )
        propre = pd.DataFrame(
            {
                "Grandeur": df_hp["cible"].map(NOMS_GRANDEURS),
                "Modèle": df_hp["modele"],
                "R² validation croisée": [
                    f"{m:.3f} ± {e:.3f}".replace(".", ",")
                    for m, e in zip(df_hp["R2_CV_moyenne"], df_hp["R2_CV_ecart_type"])
                ],
                "R² test final": df_hp["R2_test"],
                "Meilleur réglage trouvé": df_hp["parametres"].str.replace("[{}']", "", regex=True),
            }
        )
        tableau(propre, column_config={"R² test final": st.column_config.NumberColumn(format="%.3f")})


def afficher_etude_taille():
    df_n = _lire_csv(CHEMIN_RESULTATS_N)
    if df_n is None or df_n.empty:
        return
    with st.expander("Pourquoi utiliser 200 contrats (le maximum) ?"):
        st.markdown(
            "Plus on donne d'exemples aux modèles, mieux ils apprennent. Le tableau montre le **R²** (en validation "
            "croisée, médiane de 5 tirages) selon le nombre de contrats N. Les scores s'améliorent presque partout "
            "jusqu'à N = 200, qui est la limite fixée par le sujet : c'est la taille conseillée. "
            "Un R² négatif signifie que le modèle fait pire que de prédire la moyenne."
        )
        large = df_n.pivot_table(index=["cible", "modele"], columns="N", values="R2_CV_mediane").reset_index()
        large["cible"] = large["cible"].map(NOMS_GRANDEURS)
        large.columns = [c if isinstance(c, str) else f"N = {c}" for c in large.columns]
        large = large.rename(columns={"cible": "Grandeur", "modele": "Modèle"})
        tableau(large)


def proposer_guide():
    """Propose le guide utilisateur au téléchargement, s'il est présent."""
    chemin = Path(__file__).with_name(NOM_GUIDE_UTILISATEUR)
    if not chemin.exists():
        return
    st.download_button(
        "Télécharger le guide utilisateur (PDF)",
        data=chemin.read_bytes(),
        file_name=NOM_GUIDE_UTILISATEUR,
        mime="application/pdf",
        help="Installation, paramètres du contrat, lecture des résultats, interprétation des scores et dépannage.",
    )


def afficher_mode_emploi():
    with st.expander("Comment utiliser cet outil ? (à lire en premier)", expanded=not st.session_state.get("calcul_fait")):
        st.markdown(
            """
**À quoi ça sert ?** À estimer le prix d'une **rente viagère** : une somme versée chaque année à une personne, tant
qu'elle est en vie, pendant une durée limitée et éventuellement après un délai d'attente (le *différé*).
L'outil calcule trois montants :

- la **prime unique** : le prix à payer en une seule fois pour obtenir cette rente ;
- la **prime annuelle** : le prix si l'on préfère payer un peu chaque année ;
- la **réserve** : la somme que l'assureur doit avoir mise de côté en cours de contrat pour tenir ses engagements.

Chaque montant est obtenu de **deux façons**, que l'outil compare :

1. le **calcul actuariel** : une formule exacte, qui utilise une table de mortalité officielle (TGF05). C'est la **référence** ;
2. le **Machine Learning** : des programmes qui *apprennent* sur des contrats simulés (jusqu'à 200) à deviner ces montants sans formule.

**En 3 étapes :**

1. **Décrivez le contrat** (âge, durée, montant de la rente…). Une phrase résume ensuite ce que vous avez choisi.
2. **Réglez la simulation** (nombre de contrats pour l'apprentissage), puis cliquez sur **Calculer et entraîner les modèles**.
3. **Lisez les résultats** dans les quatre onglets : comparaison des montants, qualité des modèles, courbe d'apprentissage et dataset.

*Si vous ne savez pas quoi choisir, gardez les valeurs proposées : elles forment un exemple complet.*
            """
        )
    with st.expander("Lexique"):
        st.markdown(
            """
- **Prime** : somme payée par le client à l'assureur.
- **Réserve (ou provision)** : somme que l'assureur doit garder en réserve à un instant donné pour tenir ses engagements futurs
  (rentes restantes à verser, moins primes restantes à recevoir). Elle est nulle à la signature du contrat.
- **Différé** : délai d'attente avant le premier versement de la rente.
- **Taux technique** : taux d'intérêt supposé pour valoriser aujourd'hui des montants versés plus tard.
- **Table de mortalité TGF05** : table officielle française qui donne, pour chaque année de naissance et chaque âge, la proportion de survivants.
- **Génération** : année de naissance de l'assuré (elle choisit la bonne colonne de la table).
- **Machine Learning** : méthodes qui apprennent à partir d'exemples plutôt que d'appliquer une formule.
- **Dataset** : le jeu de contrats simulés sur lequel les modèles apprennent.
            """
        )


def main():
    st.set_page_config(page_title="ActuarAI", layout="wide")
    appliquer_style_web()
    proposer_guide()
    afficher_mode_emploi()

    try:
        table = charger_table()
    except Exception as erreur:
        st.error(f"Impossible de charger la table TGF05 ({CHEMIN_TABLE_PAR_DEFAUT.name}) : {erreur}")
        st.stop()

    # ------------------------------------------------------------------ Étape 1 : le contrat
    st.markdown('<div class="section-bubble">1. Décrivez le contrat</div>', unsafe_allow_html=True)
    with st.container(border=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            x = st.selectbox("Âge de l'assuré (x)", AGES_X, index=1, help="Âge de l'assuré à la souscription du contrat.")
            m = st.selectbox(
                "Nombre d'années de paiement des primes (m)",
                M_PRIMES,
                index=2,
                help="Le client paie une prime au début de chacune de ces années (tant qu'il est en vie).",
            )
            i = st.selectbox(
                "Taux technique (i)",
                TAUX,
                index=2,
                format_func=lambda v: f"{v:.1%}".replace(".", ","),
                help="Taux d'intérêt supposé : plus il est élevé, moins le contrat coûte cher aujourd'hui.",
            )
        with col2:
            m_prime = st.selectbox(
                "Délai d'attente avant la rente (m')",
                M_DIFFERES,
                index=2,
                help="Nombre d'années sans rente après la signature (le « différé »). 0 = la rente commence dès la fin de la 1re année.",
            )
            n = st.selectbox(
                "Durée maximale de la rente (n)",
                N_RENTES,
                index=2,
                help="Nombre maximal de versements de la rente, un par an en fin d'année, tant que l'assuré est en vie.",
            )
            A = st.selectbox(
                "Montant de la rente par an (A)",
                MONTANTS_A,
                index=4,
                help="Somme reçue chaque année par l'assuré, en euros.",
            )
        with col3:
            # La réserve n'est observée que sur la durée du contrat, comme dans le dataset généré
            # (t entier entre 1 et max(m, m' + n)). La borne suit donc les paramètres choisis.
            horizon_reserve = int(max(m, m_prime + n))
            cle_t = "instant_reserve_t"
            if cle_t not in st.session_state:
                st.session_state[cle_t] = 1
            # Si l'horizon diminue, on ramène t dans la plage autorisée avant de créer le widget.
            st.session_state[cle_t] = int(min(max(st.session_state[cle_t], 1), horizon_reserve))
            t = st.number_input(
                "Année d'observation de la réserve (t)",
                min_value=1,
                max_value=horizon_reserve,
                step=1,
                key=cle_t,
                help=(
                    "Nombre d'années écoulées depuis la signature, au moment où l'on calcule la réserve "
                    f"(de 1 à {horizon_reserve}, la durée du contrat). À la signature (t = 0), la réserve est "
                    "toujours nulle : c'est pourquoi l'outil commence à t = 1."
                ),
            )
            gen_auto = generation_outil(x)
            gens_valides = table.generations_possibles(x)
            mode_gen = st.radio(
                "Année de naissance de l'assuré",
                options=[
                    f"Automatique ({ANNEE_REFERENCE} − âge)",
                    "Je la choisis",
                ],
                help=(
                    "L'année de naissance détermine la colonne de la table de mortalité utilisée. En mode automatique, "
                    f"elle vaut {ANNEE_REFERENCE} moins l'âge (plafonnée à {GENERATION_MAX}, dernière année de la table). "
                    f"{ANNEE_REFERENCE} est une année de référence fixe, pour que les résultats restent reproductibles."
                ),
            )
            if mode_gen.startswith("Automatique"):
                generation = gen_auto
            else:
                idx_defaut = gens_valides.index(gen_auto) if gen_auto in gens_valides else len(gens_valides) - 1
                generation = st.selectbox("Année de naissance", gens_valides, index=idx_defaut)

        st.info(resume_contrat(x, generation, m, m_prime, n, i, A, int(t)))
        if m > m_prime + n:
            st.warning(
                "Ce contrat prévoit de payer des primes **après la fin de la rente** (m > m' + n). "
                "La réserve peut alors devenir **négative** : les primes qu'il reste à recevoir dépassent la rente qu'il reste à verser."
            )

    # ------------------------------------------------------------------ Étape 2 : la simulation
    st.markdown('<div class="section-bubble">2. Réglez la simulation Machine Learning</div>', unsafe_allow_html=True)
    with st.container(border=True):
        c_n, c_graine = st.columns(2)
        taille_n = c_n.slider(
            "Nombre de contrats simulés pour l'apprentissage (N)",
            min_value=1,
            max_value=200,
            value=N_DEFAUT,
            help=(
                "Les modèles apprennent sur N contrats tirés au hasard, dont les montants exacts sont calculés par la formule. "
                "Plus N est grand, meilleures sont les estimations (200 est le maximum)."
            ),
        )
        seed = c_graine.number_input(
            "Graine aléatoire",
            min_value=0,
            max_value=9999,
            value=42,
            step=1,
            help="Numéro qui fixe le tirage au hasard : avec la même graine, vous retrouvez exactement les mêmes contrats et les mêmes résultats.",
        )

        with st.expander("Réglage avancé des modèles (facultatif, pour utilisateurs avertis)"):
            st.caption(
                "Chaque modèle a des « boutons de réglage ». Les valeurs par défaut conviennent très bien ; "
                "les modifier permet de voir leur effet sur la qualité des estimations."
            )
            c1, c2, c3, c4 = st.columns(4)
            n_estimators = c1.slider(
                "Nombre d'arbres",
                20, 250, N_ESTIMATORS_DEFAUT, step=10,
                help="Random Forest et Gradient Boosting : nombre d'arbres de décision combinés.",
            )
            max_depth = c2.slider(
                "Profondeur des arbres",
                2, 15, MAX_DEPTH_DEFAUT, step=1,
                help="Random Forest et Gradient Boosting : nombre de questions successives posées par chaque arbre (le Gradient Boosting est limité à 4).",
            )
            learning_rate = c3.select_slider(
                "Vitesse d'apprentissage",
                options=[0.01, 0.03, 0.06, 0.1, 0.15],
                value=LEARNING_RATE_DEFAUT,
                help="Gradient Boosting : plus elle est faible, plus l'apprentissage est prudent.",
            )
            ridge_alpha = c4.select_slider(
                "Régularisation (Ridge)",
                options=[0.01, 0.1, 1.0, 10.0, 100.0],
                value=ALPHA_DEFAUT,
                help="Ridge polynomial : plus elle est forte, plus le modèle reste simple (ce qui évite de « trop coller » aux exemples).",
            )

        reglages = (int(taille_n), int(seed), int(n_estimators), int(max_depth), float(learning_rate), float(ridge_alpha))
        if st.button("Calculer et entraîner les modèles", type="primary"):
            with st.spinner("Génération du dataset et entraînement des modèles en cours..."):
                df_calc, res_calc = construire_modeles(*reglages)
            st.session_state["calcul_fait"] = True
            st.session_state["df"] = df_calc
            st.session_state["resultats_ml"] = res_calc
            st.session_state["reglages_calcules"] = reglages
            st.session_state["hyperparams"] = {
                "n_estimators": reglages[2],
                "max_depth": reglages[3],
                "learning_rate": reglages[4],
                "ridge_alpha": reglages[5],
                "seed": reglages[1],
            }

    if not st.session_state.get("calcul_fait"):
        st.info("Choisissez votre contrat ci-dessus, puis cliquez sur **Calculer et entraîner les modèles** pour voir les résultats.")
        return

    if st.session_state.get("reglages_calcules") != reglages:
        st.warning(
            "Vous avez modifié la simulation (N, graine ou réglage avancé) depuis le dernier calcul : "
            "les résultats ci-dessous sont **anciens**. Cliquez de nouveau sur « Calculer et entraîner les modèles »."
        )

    df = st.session_state["df"]
    resultats_ml = st.session_state["resultats_ml"]
    hp = st.session_state["hyperparams"]

    actu = {
        "prime_unique": prime_unique(table, x, n, i, A, m_prime, generation),
        "prime_annuelle": prime_annuelle(table, x, m, n, i, A, m_prime, generation),
        "provision": provision(table, x, m, n, i, A, m_prime, generation, int(t)),
    }
    params_contrat = {"x": x, "m": m, "n": n, "i": i, "A": A, "m_prime": m_prime, "generation": generation, "t": int(t)}
    preds = predire_avec_ml(resultats_ml, params_contrat)
    noms = {
        "prime_unique": "Prime unique",
        "prime_annuelle": "Prime annuelle",
        "provision": f"Réserve (t={int(t)})",
    }

    # ------------------------------------------------------------------ Résultats
    st.markdown('<div class="section-bubble">3. Résultats pour votre contrat</div>', unsafe_allow_html=True)
    st.caption("Montants exacts, calculés par la formule actuarielle (la référence) :")
    k1, k2, k3 = st.columns(3)
    k1.metric("Prime unique", euros(actu["prime_unique"]), help="Prix à payer en une seule fois à la signature.")
    k2.metric(
        "Prime annuelle",
        euros(actu["prime_annuelle"]),
        help=f"Prix à payer chaque année pendant {pluriel(m, 'an')}, en début d'année.",
    )
    k3.metric(
        f"Réserve à t = {int(t)}",
        euros(actu["provision"]),
        help="Somme que l'assureur doit avoir mise de côté à cet instant pour tenir ses engagements.",
    )
    if actu["provision"] < 0:
        st.caption(
            "La réserve est négative : à cet instant, les primes qu'il reste à encaisser dépassent la rente qu'il reste à verser."
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Actuariel vs Machine Learning",
            "Qualité des modèles",
            "Courbe d'apprentissage",
            "Dataset généré",
        ]
    )

    # ------------------------------------------------------------ Onglet 1 : comparaison
    with tab1:
        st.markdown(
            "Pour **votre contrat**, voici ce que chaque modèle de Machine Learning estime, comparé au montant exact. "
            "L'**écart** vaut *estimation ML − montant exact* : positif = le modèle surestime, négatif = il sous-estime."
        )
        lignes = []
        for cible, libelle in noms.items():
            for modele, valeur_ml in preds[cible].items():
                reference = actu[cible]
                ecart = valeur_ml - reference
                lignes.append(
                    {
                        "Grandeur": libelle,
                        "Modèle ML": modele,
                        "Montant exact (€)": reference,
                        "Estimation ML (€)": valeur_ml,
                        "Écart (€)": ecart,
                        "Écart (%)": ecart / reference * 100 if abs(reference) > 1e-9 else np.nan,
                    }
                )
        df_comp = pd.DataFrame(lignes)
        tableau(
            df_comp,
            column_config={
                "Montant exact (€)": st.column_config.NumberColumn(format="%.2f"),
                "Estimation ML (€)": st.column_config.NumberColumn(format="%.2f"),
                "Écart (€)": st.column_config.NumberColumn(format="%+.2f"),
                "Écart (%)": st.column_config.NumberColumn(format="%+.1f %%"),
            },
        )

        figure = figure_comparaison(actu, preds, noms)
        st.pyplot(figure)
        plt.close(figure)
        st.caption("La barre bleu nuit est le montant exact ; la ligne pointillée la prolonge pour comparer plus facilement.")

        st.markdown("**Le plus proche du montant exact pour ce contrat :**")
        for cible, libelle in noms.items():
            sous_tableau = df_comp[df_comp["Grandeur"] == libelle]
            meilleur = sous_tableau.loc[sous_tableau["Écart (€)"].abs().idxmin()]
            pct = meilleur["Écart (%)"]
            detail = f", soit {pourcentage(pct)}" if np.isfinite(pct) else ""
            st.markdown(f"- {libelle} : **{meilleur['Modèle ML']}** (écart de {euros(meilleur['Écart (€)'])}{detail})")
        st.info(
            "Attention : un seul contrat ne suffit pas pour juger un modèle. Le modèle le plus proche ici peut être "
            "moins bon en général : consultez l'onglet **Qualité des modèles** pour une évaluation sur de nombreux contrats."
        )
        st.download_button(
            "Télécharger cette comparaison (CSV)",
            data=df_comp.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
            file_name="comparaison_actuariel_ml.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------ Onglet 2 : qualité
    with tab2:
        st.markdown(
            "Cet onglet répond à la question : **ces modèles sont-ils fiables en général**, et pas seulement pour votre contrat ? "
            "Pour le savoir, on cache une partie des contrats simulés aux modèles, puis on compare leurs estimations aux montants exacts."
        )
        with st.expander("Comment lire ces scores ?"):
            st.markdown(
                "- **R²** : note de 0 à 1 (1 = estimations parfaites). Un R² proche de 0 signifie que le modèle ne fait pas mieux "
                "que de toujours répondre la moyenne ; un R² **négatif** signifie qu'il fait pire.\n"
                "- **R² test** : note obtenue sur les contrats mis de côté (environ 1/4 du dataset).\n"
                "- **R² validation croisée** : même idée, mais refaite sur plusieurs découpages du dataset. C'est la note la plus fiable.\n"
                "- **MAE** : erreur moyenne, en euros. **RMSE** : erreur en euros qui pénalise davantage les grosses erreurs.\n"
                "- **Fiabilité** : lecture simplifiée du R² en validation croisée (très bonne ≥ 0,90 ; bonne ≥ 0,75 ; moyenne ≥ 0,50 ; sinon faible).\n\n"
                "Un bon R² ne garantit pas une bonne estimation de **chaque** contrat : les grosses valeurs pèsent plus que les petites dans la note."
            )
        if len(df) < 8:
            st.info("Dataset trop petit (N < 8) : pas de découpage train/test, les scores ne sont pas calculés.")

        premiere_cible = next(iter(resultats_ml))
        st.markdown("**Modèles et réglages utilisés**")
        tableau(
            pd.DataFrame(
                [{"Modèle ML": nom, "Réglages": p} for nom, p in resultats_ml[premiere_cible]["params"].items()]
            )
        )
        st.caption(
            "Les modèles apprennent à partir de l'âge, des durées, du taux, de l'année de naissance (et de l'instant t pour la réserve), "
            "ainsi que de quelques variables calculées (durée totale, années restantes…). Le montant de la rente A n'est pas appris : "
            "les modèles estiment le montant pour 1 € de rente, puis le multiplient par A, car tous les montants lui sont proportionnels."
        )

        scores = []
        for cible, info in resultats_ml.items():
            for modele, s in info["scores"].items():
                scores.append(
                    {
                        "Grandeur": NOMS_GRANDEURS[cible],
                        "Modèle": modele,
                        "Fiabilité": fiabilite(s["R2_CV"]),
                        "R² validation croisée": s["R2_CV"],
                        "R² test": s["R2_test"],
                        "MAE (€)": s["MAE"],
                        "RMSE (€)": s["RMSE"],
                    }
                )
        df_scores = pd.DataFrame(scores)
        st.markdown("**Scores d'évaluation**")
        tableau(
            df_scores,
            column_config={
                "R² validation croisée": st.column_config.NumberColumn(format="%.3f"),
                "R² test": st.column_config.NumberColumn(format="%.3f"),
                "MAE (€)": st.column_config.NumberColumn(format="%.2f"),
                "RMSE (€)": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        if len(df) >= 8:
            st.markdown("**Meilleur modèle par grandeur** (d'après le R² en validation croisée) :")
            for cible, libelle in NOMS_GRANDEURS.items():
                partie = df_scores[df_scores["Grandeur"] == libelle]
                meilleur = partie.loc[partie["R² validation croisée"].idxmax()]
                st.markdown(
                    f"- {libelle} : **{meilleur['Modèle']}** "
                    f"(R² = {meilleur['R² validation croisée']:.2f}, fiabilité {meilleur['Fiabilité'].lower()})".replace(".", ",")
                )

            st.markdown("**Les estimations sont-elles proches des montants exacts ?**")
            st.caption(
                "Chaque point est un contrat du dataset. Son estimation vient d'un modèle qui ne l'avait jamais vu. "
                "Plus les points sont proches de la ligne pointillée, plus le modèle est précis."
            )
            c_pv1, c_pv2 = st.columns(2)
            cible_pv = c_pv1.selectbox(
                "Grandeur", list(NOMS_GRANDEURS), format_func=lambda k: NOMS_GRANDEURS[k], key="pv_cible"
            )
            modele_pv = c_pv2.selectbox("Modèle", list(resultats_ml[cible_pv]["modeles"]), key="pv_modele")
            exact, estime = calcul_predictions_croisees(df, cible_pv, modele_pv, hp)
            col_graph, col_texte = st.columns([3, 2])
            with col_graph:
                figure = figure_prediction(
                    exact, estime, f"{modele_pv} — {NOMS_GRANDEURS[cible_pv]}", log=cible_pv != "provision"
                )
                st.pyplot(figure)
                plt.close(figure)
            with col_texte:
                significatif = np.abs(exact) > 1.0
                erreur_relative = np.abs(estime - exact)[significatif] / np.abs(exact)[significatif]
                if erreur_relative.size:
                    st.metric(
                        "Contrats estimés à moins de 10 % près",
                        f"{np.mean(erreur_relative <= 0.10) * 100:.0f} %",
                        help="Part des contrats du dataset dont l'estimation est à moins de 10 % du montant exact.",
                    )
                    st.metric(
                        "Erreur typique (médiane)",
                        f"{np.median(erreur_relative) * 100:.1f} %".replace(".", ","),
                        help="La moitié des contrats sont estimés avec une erreur inférieure à cette valeur.",
                    )
                if cible_pv != "provision":
                    st.caption("Les deux axes sont en échelle logarithmique : chaque graduation multiplie le montant par 10.")

        afficher_etude_hyperparametres()
        afficher_etude_taille()

    # ------------------------------------------------------------ Onglet 3 : courbe d'apprentissage
    with tab3:
        st.markdown(
            "Cette courbe montre **comment l'erreur du modèle évolue quand on lui donne plus de contrats pour apprendre**. "
            "La courbe bleue est l'erreur sur les contrats déjà vus à l'entraînement, la courbe orange l'erreur sur des contrats inconnus. "
            "Une erreur plus basse est meilleure."
        )
        with st.expander("Comment l'interpréter ?"):
            st.markdown(
                "- **Les deux courbes sont proches et basses** : le modèle apprend bien et généralise bien.\n"
                "- **La courbe orange reste bien au-dessus de la bleue** : le modèle « apprend par cœur » ses exemples sans bien "
                "généraliser (*surapprentissage*).\n"
                "- **La courbe orange descend encore à droite** : donner davantage de contrats améliorerait le modèle."
            )
        if len(df) < 8:
            st.info("Augmentez la taille du dataset (N ≥ 8) pour afficher la courbe d'apprentissage.")
        else:
            c_lc1, c_lc2 = st.columns(2)
            cible_lc = c_lc1.selectbox(
                "Grandeur", list(NOMS_GRANDEURS), format_func=lambda k: NOMS_GRANDEURS[k], key="lc_cible"
            )
            modele_lc = c_lc2.selectbox("Modèle", list(resultats_ml[cible_lc]["modeles"].keys()), key="lc_modele")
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
            fig, ax = plt.subplots(figsize=(6.8, 3.6))
            ax.plot(tailles, rmse_train, marker="o", color=NUIT, label="Erreur sur les contrats d'entraînement")
            ax.plot(tailles, rmse_val, marker="s", color=FRAMBOISE, label="Erreur sur des contrats inconnus")
            ax.set_xlabel("Nombre de contrats utilisés pour apprendre", fontsize=8.5, color=ENCRE_DOUCE)
            ax.set_ylabel("Erreur typique (RMSE), en €", fontsize=8.5, color=ENCRE_DOUCE)
            ax.set_title(f"{modele_lc} — {NOMS_GRANDEURS[cible_lc]}", fontsize=10.5, fontweight="bold", color=NUIT, pad=8)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(fontsize=8, frameon=False)
            _habiller_axe(ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            lecture = []
            if rmse_val[-1] > 1.5 * max(rmse_train[-1], 1e-9):
                lecture.append(
                    "L'erreur sur des contrats inconnus est nettement plus élevée que sur les contrats d'entraînement : "
                    "le modèle **surapprend** un peu."
                )
            else:
                lecture.append("Les deux erreurs sont proches : le modèle **généralise bien**.")
            if len(rmse_val) >= 2 and rmse_val[-1] < 0.95 * rmse_val[-2]:
                lecture.append("L'erreur sur contrats inconnus baisse encore : **plus de contrats amélioreraient le modèle**.")
            else:
                lecture.append("L'erreur sur contrats inconnus se stabilise : ajouter des contrats apporterait peu.")
            st.info(" ".join(lecture))

    # ------------------------------------------------------------ Onglet 4 : dataset
    with tab4:
        st.markdown(
            "Le **dataset** est l'ensemble des contrats fictifs sur lesquels les modèles apprennent. Chaque contrat est tiré au hasard "
            "dans les valeurs autorisées, puis ses montants exacts sont calculés avec la formule actuarielle. "
            "Cet onglet le décrit : montants obtenus, paramètres tirés, relations entre variables, statistiques."
        )

        if len(df) < 3:
            st.info("Augmentez la taille du dataset (N ≥ 3) pour afficher les graphiques d'étude.")
        else:
            st.markdown("**Répartition des montants calculés**")
            figure = figure_distributions(df)
            st.pyplot(figure)
            plt.close(figure)
            negatifs = int((df["provision"] < 0).sum())
            if negatifs:
                st.caption(
                    f"La réserve est négative sur {negatifs} contrat(s) sur {len(df)} : c'est le cas lorsque "
                    "les primes restant à payer dépassent la rente encore due. Les primes sont très inégales "
                    "(quelques gros montants, beaucoup de petits), d'où l'échelle logarithmique : "
                    "chaque graduation multiplie le montant par 10."
                )
            else:
                st.caption(
                    "Toutes les réserves sont positives ou nulles sur ce tirage. Les primes sont très inégales "
                    "(quelques gros montants, beaucoup de petits), d'où l'échelle logarithmique."
                )

            st.markdown("**Répartition des paramètres tirés**")
            figure = figure_parametres(df)
            st.pyplot(figure)
            plt.close(figure)
            st.caption(
                "Chaque paramètre est tiré au hasard, avec la même chance pour chaque valeur autorisée : "
                "les effectifs sont donc proches de N divisé par le nombre de valeurs possibles."
            )

            st.markdown("**Relations entre variables**")
            figure = figure_relations(df)
            st.pyplot(figure)
            plt.close(figure)
            st.caption(
                "À gauche : la prime unique augmente avec la durée n de la rente et avec le montant A (couleur). "
                "À droite : la réserve évolue avec l'instant t ; elle s'annule une fois les engagements terminés "
                "(à partir de max(m, m' + n)) ou au décès de l'assuré, et peut être négative selon les paramètres tirés."
            )

        st.markdown("**Statistiques descriptives**")
        stats = resumer_dataset(df).round(2)
        stats = stats.rename(
            columns={"count": "effectif", "mean": "moyenne", "std": "écart-type", "min": "minimum", "median": "médiane", "max": "maximum"}
        )
        tableau(stats, hide_index=False)
        st.caption(
            "Lecture : la moyenne est la valeur « typique », la médiane sépare les contrats en deux moitiés égales, "
            "l'écart-type mesure la dispersion. "
            "Variables : x = âge, m = années de primes, n = durée de la rente, i = taux, A = rente annuelle, m_prime = différé, "
            "generation = année de naissance, t = instant d'observation de la réserve ; prime_unique, prime_annuelle et provision "
            "(la réserve) sont les montants calculés, en €."
        )
        st.markdown("**Aperçu des 30 premiers contrats**")
        tableau(df.head(30))
        st.download_button(
            "Télécharger le dataset généré (CSV)",
            data=df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
            file_name=f"dataset_actuarai_N{len(df)}_seed{hp['seed']}.csv",
            mime="text/csv",
        )


main()
