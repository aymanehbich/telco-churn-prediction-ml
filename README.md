# Projet Machine Learning - Prediction du Churn Client

**Etudiant:** Hbich Aymane
**Cours:** Machine Learning - Master ISI S1
**Date:** Janvier 2026
**Dataset:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

---

## 1. Objectif du Projet

L'objectif de ce projet est de predire le depart (churn) des clients d'une entreprise de telecommunications.
Le projet couvre l'ensemble du pipeline de Machine Learning :

- Exploration et visualisation des donnees
- Pretraitement (nettoyage, encodage, normalisation)
- Reduction de dimensionnalite (PCA, t-SNE, NMF)
- Clustering non supervise (K-Means, Hierarchique, DBSCAN)
- Classification supervisee (8 algorithmes)
- Suivi des experiences avec MLFlow
- Analyse business et recommandations strategiques

---

## 2. Dataset

Le dataset **Telco Customer Churn** contient les informations de 7043 clients d'une entreprise de telecommunications.

| Propriete | Valeur |
|-----------|--------|
| Nombre de clients | 7 043 |
| Nombre de variables | 21 |
| Variable cible | `Churn` (Yes / No) |
| Taux de churn | 26.54% (1 869 clients) |
| Source | [Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |

### Variables du dataset

| Variable | Type | Description |
|----------|------|-------------|
| `customerID` | String | Identifiant unique du client |
| `gender` | Categorielle | Sexe du client (Male / Female) |
| `SeniorCitizen` | Binaire | Client senior (0 = Non, 1 = Oui) |
| `Partner` | Categorielle | A un partenaire (Yes / No) |
| `Dependents` | Categorielle | A des personnes a charge (Yes / No) |
| `tenure` | Numerique | Nombre de mois en tant que client |
| `PhoneService` | Categorielle | Service telephonique (Yes / No) |
| `MultipleLines` | Categorielle | Lignes multiples (Yes / No / No phone service) |
| `InternetService` | Categorielle | Type de service internet (DSL / Fiber optic / No) |
| `OnlineSecurity` | Categorielle | Securite en ligne (Yes / No / No internet service) |
| `OnlineBackup` | Categorielle | Sauvegarde en ligne (Yes / No / No internet service) |
| `DeviceProtection` | Categorielle | Protection appareil (Yes / No / No internet service) |
| `TechSupport` | Categorielle | Support technique (Yes / No / No internet service) |
| `StreamingTV` | Categorielle | Streaming TV (Yes / No / No internet service) |
| `StreamingMovies` | Categorielle | Streaming films (Yes / No / No internet service) |
| `Contract` | Categorielle | Type de contrat (Month-to-month / One year / Two year) |
| `PaperlessBilling` | Categorielle | Facturation electronique (Yes / No) |
| `PaymentMethod` | Categorielle | Methode de paiement (4 modalites) |
| `MonthlyCharges` | Numerique | Charges mensuelles ($) |
| `TotalCharges` | Numerique | Charges totales ($) |
| `Churn` | Categorielle | Le client a quitte (Yes / No) - **Variable cible** |

---

## 3. Structure du Projet

```
telco-churn-prediction-ml/
|
|-- README.md                                      # Ce fichier
|-- WA_Fn-UseC_-Telco-Customer-Churn.csv           # Dataset original
|
|-- Churn_Prediction_All_Steps.ipynb               # Notebook complet (toutes les etapes)
|
|-- 01_Exploration.ipynb                           # Exploration et visualisations
|-- 02_Preprocessing.ipynb                         # Pretraitement des donnees
|-- 03_Dimensionality_Reduction_Clustering.ipynb   # Reduction de dim. et clustering
|-- 04_Classification_Models.ipynb                 # Modeles de classification
|-- 05_Business_Insights.ipynb                     # Insights business et recommandations
|
|-- processed_data.pkl                             # Donnees pretraitees (genere par 02)
|
|-- images/                                        # Figures generees par les notebooks
|   |-- fig_exploration.png                        # Visualisations exploratoires
|   |-- fig_correlations.png                       # Heatmap des correlations
|   |-- fig_dim_reduction.png                      # PCA, t-SNE, NMF
|   |-- fig_clustering.png                         # K-Means, Hierarchique, DBSCAN
|   |-- fig_model_comparison.png                   # Comparaison des modeles
|   |-- fig_roc_curves.png                         # Courbes ROC
|   |-- fig_confusion_matrix.png                   # Matrice de confusion
|   |-- fig_feature_importance.png                 # Importance des features
|   |-- fig_contract_churn.png                     # Churn par type de contrat
|
|-- mlruns/                                        # Logs et artefacts MLFlow
|-- mlflow.db                                      # Base de donnees MLFlow
```

---

## 4. Description des Notebooks

### Version complete

**`Churn_Prediction_All_Steps.ipynb`** - Contient l'ensemble du projet en un seul fichier, de l'exploration des donnees jusqu'aux recommandations business.

### Version separee (5 notebooks)

#### `01_Exploration.ipynb` - Exploration des Donnees
- Chargement du fichier CSV
- Apercu des donnees (`head`, `info`, `describe`)
- Analyse de la variable cible (distribution du churn)
- Verification des valeurs manquantes
- Visualisations exploratoires :
  - Distribution du churn
  - Distribution de la duree (tenure)
  - Distribution des charges mensuelles
  - Taux de churn par type de contrat
  - Taux de churn par service internet
  - Taux de churn senior vs non-senior

#### `02_Preprocessing.ipynb` - Pretraitement des Donnees
- Suppression de la colonne `customerID`
- Conversion de `TotalCharges` en numerique (11 valeurs manquantes remplies par la mediane)
- Encodage de la variable cible (`Churn`: No=0, Yes=1)
- Label Encoding des 15 variables categorielles
- Normalisation avec `StandardScaler`
- Analyse des correlations avec la cible + heatmap
- Division stratifiee train/test (80%/20%, random_state=42)
- **Sauvegarde des donnees dans `processed_data.pkl`** pour les notebooks suivants

#### `03_Dimensionality_Reduction_Clustering.ipynb` - Reduction de Dimensionnalite & Clustering
- **Reduction de dimensionnalite :**
  - PCA (2 composantes) - Variance expliquee : 34.43%
  - t-SNE (2 composantes, perplexity=30, echantillon de 2000 points)
  - NMF (2 composantes, donnees rendues non-negatives)
  - Comparaison visuelle des 3 methodes
- **Clustering :**
  - K-Means (k=3) - Inertie : 101 480.87
  - Clustering Hierarchique Agglomeratif (k=3)
  - DBSCAN (eps=2.5, min_samples=50) - 5 clusters, 59.7% de bruit
  - Visualisation des clusters sur la projection PCA

#### `04_Classification_Models.ipynb` - Modeles de Classification & Evaluation
- Entrainement de 8 modeles avec tracking MLFlow :
  - Logistic Regression (C=10.0)
  - KNN (k=7)
  - Decision Tree (max_depth=5)
  - SVM (kernel lineaire, C=1.0)
  - Random Forest (50 arbres, max_depth=10)
  - AdaBoost (150 estimateurs)
  - Gradient Boosting (50 estimateurs, max_depth=3)
  - Neural Network MLP (couches 128-64-32, early stopping)
- Tableau comparatif des performances (Accuracy, F1-Score, ROC-AUC)
- Graphiques de comparaison
- Courbes ROC pour tous les modeles
- Analyse du meilleur modele :
  - Matrice de confusion
  - Rapport de classification detaille (precision, recall, f1-score)
- Importance des features (top 15)
- Validation croisee 5-fold

#### `05_Business_Insights.ipynb` - Insights Business & Recommandations
- Analyse du taux de churn par type de contrat
- Analyse du taux de churn par anciennete (groupes 0-12, 13-24, 25-48, 49+ mois)
- Analyse du taux de churn par service internet
- 6 recommandations strategiques detaillees
- Calcul du ROI previsionnel (hypotheses, clients sauves, gains)
- Conclusion du projet

### Ordre d'execution des notebooks separes

```
01_Exploration.ipynb             --> peut etre execute independamment
02_Preprocessing.ipynb           --> A EXECUTER EN PREMIER (genere processed_data.pkl)
03_Dim_Reduction_Clustering.ipynb --> necessite processed_data.pkl
04_Classification_Models.ipynb    --> necessite processed_data.pkl
05_Business_Insights.ipynb        --> peut etre execute independamment
```

---

## 5. Resultats des Modeles

### Comparaison des performances

| Modele | Accuracy | F1-Score | ROC-AUC |
|--------|----------|----------|---------|
| **Gradient Boosting** | **0.8034** | 0.5719 | **0.8454** |
| **AdaBoost** | 0.7963 | 0.5822 | **0.8450** |
| Logistic Regression | 0.7984 | **0.5908** | 0.8405 |
| Neural Network (MLP) | 0.7871 | 0.5902 | 0.8352 |
| Random Forest | 0.7963 | 0.5761 | 0.8350 |
| SVM | 0.7885 | 0.5669 | 0.8270 |
| Decision Tree | 0.7850 | 0.5774 | 0.8217 |
| KNN | 0.7537 | 0.5201 | 0.7750 |

**Meilleur modele :** Gradient Boosting / AdaBoost avec un ROC-AUC de ~0.845

### Validation croisee (5-fold) du meilleur modele

- Moyenne ROC-AUC : 0.8461
- Ecart-type : 0.0114
- Intervalle de confiance (95%) : 0.8461 +/- 0.0228

### Top 5 features les plus importantes

| Feature | Importance |
|---------|------------|
| Contract | 0.4362 |
| tenure | 0.1499 |
| MonthlyCharges | 0.1186 |
| OnlineSecurity | 0.0878 |
| TechSupport | 0.0580 |

---

## 6. Insights Business

### Segments a risque identifies

| Segment | Taux de churn | Action prioritaire |
|---------|---------------|-------------------|
| Contrats Month-to-month | 42.7% | Migration vers contrats long terme |
| Nouveaux clients (0-12 mois) | 47.7% | Programme d'accueil renforce |
| Clients Fiber optic | 41.9% | Audit qualite de service |
| Clients sans OnlineSecurity | Eleve | Promotion de bundles de services |

### ROI Previsionnel

| Indicateur | Valeur |
|------------|--------|
| Clients sauves par an | 374 |
| Economie cout acquisition | 149 520 EUR |
| Revenus conserves | 317 730 EUR |
| Gain total annuel | 467 250 EUR |
| Investissement | 300 000 EUR |
| **ROI Annee 1** | **56%** |

---

## 7. Technologies et Bibliotheques

| Bibliotheque | Utilisation |
|-------------|-------------|
| `pandas` | Manipulation et analyse des donnees |
| `numpy` | Calculs numeriques |
| `matplotlib` | Visualisations |
| `seaborn` | Visualisations statistiques |
| `scikit-learn` | Preprocessing, modeles ML, metriques |
| `mlflow` | Tracking des experiences et des modeles |

---

## 8. Comment Executer

### Prerequis

```bash
pip install pandas numpy matplotlib seaborn scikit-learn mlflow
```

### Execution

1. Placer le fichier `WA_Fn-UseC_-Telco-Customer-Churn.csv` dans le repertoire `telco-churn-prediction-ml/`
2. **Option A :** Executer `Churn_Prediction_All_Steps.ipynb` (tout en un)
3. **Option B :** Executer les notebooks separes dans l'ordre :
   - `02_Preprocessing.ipynb` (en premier)
   - Puis `01`, `03`, `04`, `05` dans n'importe quel ordre

### Consulter les resultats MLFlow

```bash
cd telco-churn-prediction-ml/
mlflow ui
```

Ouvrir http://localhost:5000 dans le navigateur pour visualiser les experiences, parametres et metriques de chaque modele.
