# Projet d'Apprentissage Automatique : Régression sur le Dataset Fish

## 📄 Description du Projet

Ce projet explore les techniques de **régression supervisée** appliquées à un jeu de données réel : le dataset **Fish**. L'objectif est de prédire le **poids d'un poisson** (`Weight`) en grammes à partir de ses caractéristiques morphologiques (longueurs, hauteur, largeur etc...) et de son espèce.

Le projet met en œuvre un pipeline complet de Machine Learning, allant du nettoyage des données à la comparaison de plusieurs algorithmes de régression :
1. **Régression Linéaire (LinearRegression)**
2. **Support Vector Regression Linéaire (LinearSVR)**
3. **Arbre de Décision Régresseur (DecisionTreeRegressor)**

---

## 📂 Structure du Dépôt

- **`day03_ml.ipynb`** : Le notebook Jupyter principal contenant l'intégralité du pipeline (nettoyage, prétraitement, feature selection, modélisation et évaluation).
- **`Fish.csv`** : Le jeu de données contenant les mesures morphologiques et le poids de plusieurs espèces de poissons.

---

## 🛠️ Technologies et Dépendances

Le projet est développé en **Python** et utilise les bibliothèques suivantes :

- **Manipulation de données** : `numpy`, `pandas`
- **Visualisation** : `matplotlib`, `seaborn`
- **Machine Learning** : `scikit-learn`
- **Statistiques** : `statsmodels` (pour le calcul du VIF — Variance Inflation Factor)

---

## 🚀 Installation et Exécution

1. Clonez ce dépôt sur votre machine locale.
2. Installez les dépendances requises :
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn statsmodels
   ```
3. Lancez le notebook Jupyter :
   ```bash
   jupyter notebook day03_ml.ipynb
   ```

---

## 📊 Méthodologie et Résultats

### 1. Dataset et Nettoyage des Données (`Fish.csv`)

Le jeu de données contient **159 observations** et les colonnes suivantes :

| Colonne | Description |
|---|---|
| `Species` | Espèce du poisson (7 espèces : Bream, Parkki, Perch, Pike, Roach, Smelt, Whitefish) |
| `Weight` | Poids du poisson (en grammes) — **variable cible** |
| `Length1` | Longueur verticale (cm) |
| `Length2` | Longueur diagonale (cm) |
| `Length3` | Longueur transversale (cm) |
| `Height` | Hauteur (cm) |
| `Width` | Largeur (cm) |

**Étapes de nettoyage :**
- Détection et imputation des **valeurs aberrantes** (`Weight = 0`) via un calcul de moyenne pondérée sur des poissons similaires (même espèce, largeur comparable).
- **Encodage One-Hot** de la variable catégorielle `Species` avec suppression de la première catégorie (`drop='first'`) pour éviter la multicolinéarité — la colonne `Species_Bream` sert ainsi de référence implicite.

### 2. Sélection Automatique des Caractéristiques (Feature Selection)

Une méthode de **sélection de variables ascendante** est implémentée pour identifier automatiquement le meilleur sous-ensemble de caractéristiques (`features`). Elle procède en ajoutant iterativement les variables qui maximisent le score **R²** sur les données de test.

**Résultat :** les meilleures caractéristiques identifiées varient légèrement selon le modèle, mais incluent généralement les trois longueurs, la hauteur et les espèces Pike et Smelt.

### 3. Modèles de Régression et Performances

| Modèle | Meilleurs Features | R² | RMSE |
|---|---|---|---|
| **LinearRegression** | `Length1`, `Length2`, `Length3`, `Height`, `Species_Pike`, `Species_Smelt` | **0.9417** | **84.50 g** |
| **LinearSVR** | Sélection automatique | ~0.90+ | Variable |
| **DecisionTreeRegressor** | `Length1`, `Length2`, `Length3`, `Height`, `Width`, `Species_Roach`, `Species_Smelt`, `Species_Whitefish` | **0.9620** | **68.27 g** |

#### A. Régression Linéaire (`LinearRegression`)
- Utilisation de la sélection de features automatique.
- **R² sur le jeu de test : 0.9417** (94.17% de variance expliquée)
- **RMSE : 84.50 g**
- Visualisation des résidus (prédictions vs valeurs réelles) pour valider les hypothèses du modèle.

#### B. Support Vector Regression (`LinearSVR`)
- Modèle SVR avec noyau linéaire, entraîné avec standardisation (`StandardScaler`).
- Sélection automatique des meilleures caractéristiques.
- Les warnings de non-convergence (`ConvergenceWarning`) sont supprimés pour une meilleure lisibilité.

#### C. Arbre de Décision Régresseur (`DecisionTreeRegressor`)
- Utilisation de `GridSearchCV` pour optimiser la profondeur maximale (`max_depth`), testée de 1 à 10.
- **Meilleur hyperparamètre : `max_depth = 5`**
- **R² sur le jeu de test : 0.9620** (96.20% de variance expliquée)
- **RMSE : 68.27 g** — le modèle le plus performant.
- L'arbre de décision entraîné est visualisé via `plot_tree` de `scikit-learn`.

---

## 📝 Conclusion

Le **Arbre de Décision Régresseur** s'est avéré être le modèle le plus performant avec un R² de **96.2%** et un RMSE de **68.27 g**, surpassant la Régression Linéaire (R² = 94.2%) et le LinearSVR. Ce projet illustre l'importance du nettoyage des données, de la sélection de caractéristiques et de l'optimisation des hyperparamètres pour obtenir des prédictions précises.
