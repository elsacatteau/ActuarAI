# ActuarAI : Rente viagère temporaire et différée (TGF05) & Machine Learning

Application interactive développée avec Streamlit dans le cadre du projet d'actuariat IMAFA (2026–2027). Elle calcule la **prime unique**, la **prime annuelle** et la **réserve prospective** d'une rente viagère temporaire et différée à partir de la table de mortalité TGF05, et compare ces valeurs de référence aux estimations de trois modèles de Machine Learning (**Random Forest**, **Gradient Boosting** et **Ridge polynomial**) entraînés sur des contrats simulés.


---

## Structure du projet

* `app.py` : interface Streamlit (paramétrage du contrat et de la simulation, comparaison actuariel vs ML, scores, courbe d'apprentissage, exploration du dataset et exports CSV)
* `actuariat.py` : chargement de la table `tgf05.csv` (`TableTGF05`) et calculs actuariels (`prime_unique`, `annuite_primes`, `prime_annuelle`, `provision`).
* `dataset.py` : génération aléatoire de $N$ contrats ($N \in [1, 200]$) et statistiques descriptives (`generer_dataset`, `resumer_dataset`).
* `ml.py` : préparation des variables, wrapper de normalisation par le montant de rente `A` (`ModelePrixSurA`), entraînement, validation croisée, courbe d'apprentissage et prédictions croisées.
* `etude_hyperparametres.py` : recherche d'hyperparamètres par `GridSearchCV` avec `RepeatedKFold` (5 plis × 5 répétitions) sur 200 contrats, exportant `resultats_hyperparametres.csv`.
* `etude_taille_dataset.py` : étude de l'impact de la taille $N \in \{25, 50, 100, 150, 200\}$ sur le $R^2$ en validation croisée, exportant `resultats_taille_dataset.csv`.
* `tgf05.csv` : table de mortalité TGF05 par génération et par âge.
* `Guide_utilisateur_ActuarAI.pdf` : guide utilisateur détaillé (également téléchargeable depuis l'application).
* `lancer_ActuarAI.sh` / `lancer_ActuarAI.bat` : scripts de lancement rapide.
* `requirements.txt` : dépendances Python (`streamlit`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`).

---

## Installation et lancement

### 1. Récupérer la branche

```bash
git checkout version_katell
