# ActuarAI

Calcul des primes et des réserves d'une **rente viagère temporaire et différée**, par la formule actuarielle et par **Machine Learning**.

Projet de groupe IMAFA 2026-2027 (Polytech Nice-Sophia), réalisé en Python avec une interface Streamlit.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://actuarai.streamlit.app/)

Application en ligne : [https://actuarai.streamlit.app/](https://actuarai.streamlit.app/)

## Objectif

Une rente viagère temporaire et différée verse un montant `A` à la fin de chaque année, tant que l'assuré est en vie, pendant `n` ans au plus, après un différé de `m'` ans. Les primes sont payées en début d'année pendant `m` ans.

L'application calcule trois grandeurs de deux façons et compare les résultats :

| Grandeur | Calcul actuariel (référence) | Estimation par Machine Learning |
|---|---|---|
| Prime unique | oui | oui |
| Prime annuelle | oui | oui |
| Réserve à l'instant `t` | oui | oui |

## Fonctionnalités

- Calcul actuariel exact avec la table de mortalité **TGF05**, par génération.
- Génération à la volée d'un dataset de 1 à 200 contrats tirés au hasard.
- Trois modèles comparés : **Random Forest**, **Gradient Boosting** et **Ridge polynomial**.
- Comparaison actuariel / ML sur un contrat choisi, avec écarts en euros et en pourcentage.
- Scores des modèles (R² test, R² en validation croisée, MAE, RMSE), courbe d'apprentissage et graphique « estimation contre valeur exacte ».
- Étude du dataset généré : distributions, relations entre variables, statistiques.
- Explications intégrées à l'interface (mode d'emploi, lexique, aide sur chaque paramètre) et guide utilisateur en PDF.

## Installation

Python 3.10 ou plus récent est nécessaire.

```bash
git clone <url-du-depot>
cd ActuarAI
pip install -r requirements.txt
```

## Lancement

```bash
streamlit run app.py
```

Raccourcis : double-clic sur `lancer_ActuarAI.bat` (Windows) ou `bash lancer_ActuarAI.sh` (macOS / Linux).
L'application s'ouvre dans le navigateur, en général sur http://localhost:8501.

## Utilisation

1. **Décrire le contrat** : âge `x`, années de primes `m`, différé `m'`, durée de la rente `n`, taux technique `i`, rente annuelle `A` et instant `t` de la réserve.
2. **Régler la simulation** : nombre de contrats simulés `N` (200 par défaut) et graine aléatoire.
3. Cliquer sur **Calculer et entraîner les modèles**, puis lire les quatre onglets : comparaison, qualité des modèles, courbe d'apprentissage, dataset.

Valeurs autorisées pour les paramètres :

| Paramètre | Valeurs |
|---|---|
| `x` | 20, 30, 40, 50, 60 |
| `m` | 1, 5, 10, 20, 30, 40 |
| `m'` | 0, 1, 5, 10, 20, 30, 40 |
| `n` | 1, 5, 10, 20, 30, 40 |
| `i` | 0 %, 0,5 %, 1 %, 1,5 %, 2 %, 2,5 % |
| `A` | 50, 100, 200, 400, 800, 1 000, 2 000 |

## Formules

Avec $v = \frac{1}{1+i}$ et $_kp_x = \frac{l_{x+k}}{l_x}$ (survivants lus dans la colonne de la génération de l'assuré) :

$$U = A \sum_{k=m'+1}^{m'+n} v^k\, {}_kp_x \qquad a = \sum_{k=0}^{m-1} v^k\, {}_kp_x \qquad P = \frac{U}{a}$$

$$V_t = A \sum_{k=\max(m'+1,\,t+1)}^{m'+n} v^{k-t}\, {}_{k-t}p_{x+t} \;-\; P \sum_{k=t}^{m-1} v^{k-t}\, {}_{k-t}p_{x+t}$$

où $U$ est la prime unique, $P$ la prime annuelle et $V_t$ la réserve prospective juste avant le paiement de la prime de l'année $t$.

## Machine Learning

- **Prétraitement** : standardisation, variables calculées (durée totale, ratio `m/n`) et, pour la réserve, variables « temps restant » (années, primes et rentes restantes).
- **Montant pour 1 € de rente** : primes et réserve sont proportionnelles à `A`, donc les modèles apprennent `valeur / A`, puis multiplient par `A`.
- **Évaluation** : découpage train / test (75 % / 25 %) et validation croisée.
- **Réglages** : choisis par `GridSearchCV` avec validation croisée répétée (voir `etude_hyperparametres.py`).

À titre de repère (N = 200, graine 42, réglages par défaut), R² en validation croisée :

| Grandeur | Random Forest | Gradient Boosting | Ridge polynomial |
|---|---|---|---|
| Prime unique | 0,97 | 0,99 | 0,98 |
| Prime annuelle | 0,86 | 0,88 | 0,42 |
| Réserve | 0,91 | 0,94 | 0,89 |

Un bon R² ne garantit pas une bonne estimation de chaque contrat : les gros montants pèsent davantage dans le score que les petits.

## Structure du dépôt

```
ActuarAI/
├── app.py                         # Interface Streamlit
├── actuariat.py                   # Formules actuarielles et lecture de la table TGF05
├── dataset.py                     # Génération du dataset de contrats simulés
├── ml.py                          # Modèles, scores, courbe d'apprentissage
├── tgf05.csv                      # Table de mortalité TGF05 (colonnes : age, generation, lx)
├── test_actuariat.py              # Tests unitaires
├── etude_hyperparametres.py       # Recherche des réglages des modèles
├── etude_taille_dataset.py        # Effet de la taille N sur la qualité
├── resultats_hyperparametres.csv  # Résultats de l'étude des réglages
├── resultats_taille_dataset.csv   # Résultats de l'étude de N
├── Guide_utilisateur_ActuarAI.pdf # Guide utilisateur
├── requirements.txt
└── lancer_ActuarAI.bat / .sh      # Lanceurs
```

## Tests et études

```bash
python -m pip install pytest
python -m pytest test_actuariat.py     # tests unitaires
python etude_hyperparametres.py        # environ 3 minutes
python etude_taille_dataset.py         # environ 1 à 2 minutes
```

## Limites

- Le calcul actuariel est la référence ; les estimations ML sont des approximations valables dans le domaine couvert par le dataset.
- Les paramètres sont tirés indépendamment : certains contrats sont peu réalistes, par exemple lorsque `m > m' + n` (primes payées après la fin de la rente), ce qui peut donner des réserves négatives.
- L'année de référence pour déduire la génération (`2026 − x`, plafonnée à 2005) est fixée dans `actuariat.py` pour que les résultats soient reproductibles.

## Source des données

Table de mortalité **TGF05** : [Légifrance, JORFTEXT000000241832](https://www.legifrance.gouv.fr/loda/id/JORFTEXT000000241832).
