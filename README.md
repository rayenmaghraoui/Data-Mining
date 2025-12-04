# 🛍️ Analyse de Données - Online Retail

Application web interactive d'analyse de données pour la vente en ligne, utilisant des techniques de Data Mining et Machine Learning pour la segmentation client et l'analyse des comportements d'achat.

## 📋 Description

Ce projet analyse un dataset de transactions de vente en ligne pour :
- Segmenter les clients selon leur comportement d'achat (analyse RFM)
- Découvrir des patterns d'association entre produits
- Générer des recommandations business actionnables

## 🚀 Fonctionnalités

### 1. Préparation des données
- Chargement et nettoyage des données
- Suppression des valeurs manquantes et outliers
- Statistiques descriptives

### 2. Segmentation Client (RFM)
- **Recency** : Nombre de jours depuis le dernier achat
- **Frequency** : Nombre de transactions
- **Monetary** : Montant total dépensé
- Clustering avec **KMeans** et **CAH** (Classification Ascendante Hiérarchique)
- Visualisations interactives des segments

### 3. Analyse des Règles d'Association
- Algorithme **Apriori** pour détecter les produits fréquemment achetés ensemble
- Génération de règles d'association (support, confidence, lift)
- Recommandations de cross-selling
- Visualisation sous forme de graphe de réseau

### 4. Recommandations Business
- Stratégies marketing ciblées par segment
- Optimisation du catalogue produit
- Actions de fidélisation client

## 🛠️ Technologies Utilisées

- **Python 3.x**
- **Streamlit** - Interface web interactive
- **Pandas** - Manipulation des données
- **Scikit-learn** - Machine Learning (KMeans, StandardScaler)
- **Scipy** - Classification Hiérarchique
- **MLxtend** - Algorithme Apriori
- **Seaborn & Matplotlib** - Visualisations
- **NetworkX** - Graphes de réseau

## 📦 Installation

1. Clonez ce repository :
```bash
git clone https://github.com/votre-username/online-retail-analysis.git
cd online-retail-analysis
```

2. Installez les dépendances :
```bash
pip install -r requirements.txt
```

3. Assurez-vous que le fichier `OnlineRetail.csv` est présent dans le dossier du projet.

## 🎮 Utilisation

Lancez l'application Streamlit :
```bash
streamlit run DMproject.py
```

L'application s'ouvrira automatiquement dans votre navigateur par défaut.

## 📊 Dataset

Le projet utilise le dataset **Online Retail** qui contient des transactions d'un magasin de vente en ligne britannique entre 2010 et 2011.

**Variables principales :**
- `InvoiceNo` : Numéro de facture
- `StockCode` : Code produit
- `Description` : Nom du produit
- `Quantity` : Quantité
- `InvoiceDate` : Date de la transaction
- `UnitPrice` : Prix unitaire
- `CustomerID` : Identifiant client
- `Country` : Pays

## 📈 Résultats

L'application génère :
- Des segments clients identifiés et profilés
- Des règles d'association pour le cross-selling
- Des visualisations interactives (scatter plots, dendrogrammes, graphes)
- Des recommandations business actionnables

## 🤝 Contribution

Les contributions sont les bienvenues ! N'hésitez pas à ouvrir une issue ou soumettre une pull request.

## 📝 Licence

Ce projet est sous licence MIT.

## 👤 Auteur

**Rayen**

## 🙏 Remerciements

- Dataset : [UCI Machine Learning Repository - Online Retail](https://archive.ics.uci.edu/ml/datasets/online+retail)
