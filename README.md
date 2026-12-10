# ActuarAI

Application Streamlit de calcul actuariel pour rentes viagères temporaires et différées (table de mortalité TGF05) et d'estimation par Machine Learning (`Random Forest` et `Gradient Boosting`).

## Fonctionnalités
- Calcul actuariel de la prime unique, de la prime annuelle et de la provision mathématique prospective à l'instant $t$ à partir de la table TGF05 (avec repli sur une approximation générationnelle si la table est absente).
- Génération d'un jeu de données de contrats simulés et entraînement de modèles de régression (`Random Forest` et `Gradient Boosting`) avec évaluation (`MAE`, `RMSE`, $R^2$ test et validation croisée).
- Comparaison directe entre les valeurs actuarielles et les prédictions Machine Learning, ainsi qu'exploration du dataset généré.
