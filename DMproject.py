import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
import numpy as np

# Configuration
st.set_page_config(layout="wide")
st.title("🧹 Préparation et exploration des données - Online Retail")

# Chargement des données
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("C:\\Users\\rayen\\Documents\\rayeeen\\Data Mining\\OnlineRetail.csv", encoding='ISO-8859-1')
        return df
    except Exception as e:
        st.error(f"❌ Fichier non lu : {e}")
        return None

df = load_data()

if df is None:
    st.stop()

st.success("✅ Données chargées avec succès")
st.subheader("Aperçu des données")
st.dataframe(df.head())

# Info rapide
st.write("**Dimensions du dataset :**", df.shape)

# Statistiques descriptives


# Nettoyage des données
st.subheader("🧼 Nettoyage des données")
st.write("1. Suppression des lignes avec CustomerID manquant.")
df_clean = df.dropna(subset=["CustomerID"])

st.write("2. Suppression des transactions avec Quantity <= 0 ou UnitPrice <= 0.")
df_clean = df_clean[(df_clean["Quantity"] > 0) & (df_clean["UnitPrice"] > 0)]

if st.checkbox("Afficher les statistiques descriptives"):
    st.write(df_clean.describe())
# Création de la variable TotalPrice
df_clean['TotalPrice'] = df_clean['Quantity'] * df_clean['UnitPrice']

st.success(f"✅ Données nettoyées : {df_clean.shape[0]} lignes restantes.")

# Aperçu des données nettoyées
if st.checkbox("Afficher un aperçu des données nettoyées"):
    st.dataframe(df_clean.head())

# Suppression des outliers
st.subheader("📉 Suppression des outliers")

def remove_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return df[(df[column] >= lower) & (df[column] <= upper)]

for col in ['Quantity', 'UnitPrice', 'TotalPrice']:
    df_clean = remove_outliers_iqr(df_clean, col)

st.success(f"✅ Dataset final : {df_clean.shape[0]} lignes après suppression des outliers.")

# Affichage final nettoyé
df_display = df_clean.copy()
df_display[['Quantity', 'UnitPrice', 'TotalPrice']] = df_display[['Quantity', 'UnitPrice', 'TotalPrice']].round(2)

if st.checkbox("Afficher les données finales nettoyées"):
    st.dataframe(df_display.head(20))

# RFM
st.subheader("📊 Calcul des variables RFM")

df_clean['InvoiceDate'] = pd.to_datetime(df_clean['InvoiceDate'])
reference_date = df_clean['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df_clean.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (reference_date - x.max()).days,
    'InvoiceNo': 'nunique',
    'TotalPrice': 'sum'
}).reset_index()

rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']
rfm[['Recency', 'Frequency', 'Monetary']] = rfm[['Recency', 'Frequency', 'Monetary']].round(2)

st.write("Nombre de clients :", rfm.shape[0])
if st.checkbox("Afficher les données RFM"):
    st.dataframe(rfm.head(20))

# Segmentation KMeans et CAH
st.subheader("🔍 Segmentation client : K-means & CAH")

scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Monetary']])

# Méthode du coude
if st.checkbox("Afficher la courbe du coude (KMeans)"):
    sse = []
    for k in range(1, 11):
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(rfm_scaled)
        sse.append(kmeans.inertia_)

    fig, ax = plt.subplots()
    ax.plot(range(1, 11), sse, marker='o')
    ax.set_title('Méthode du coude pour choisir K')
    ax.set_xlabel('Nombre de clusters')
    ax.set_ylabel('SSE')
    st.pyplot(fig)

n_clusters = st.slider("Choisissez le nombre de clusters :", 2, 10, 4)

kmeans = KMeans(n_clusters=n_clusters, random_state=42)
rfm['KMeans_Cluster'] = kmeans.fit_predict(rfm_scaled)

linkage_matrix = linkage(rfm_scaled, method='ward')
rfm['CAH_Cluster'] = fcluster(linkage_matrix, n_clusters, criterion='maxclust')

# Visualisation des clusters
st.subheader("📈 Visualisation des clusters")
tab1, tab2 = st.tabs(["KMeans", "CAH"])

with tab1:
    fig1, ax1 = plt.subplots()
    sns.scatterplot(data=rfm, x='Recency', y='Monetary', hue='KMeans_Cluster', palette='tab10', ax=ax1)
    ax1.set_title('Clusters KMeans (Recency vs Monetary)')
    st.pyplot(fig1)

with tab2:
    fig2, ax2 = plt.subplots()
    sns.scatterplot(data=rfm, x='Frequency', y='Monetary', hue='CAH_Cluster', palette='tab10', ax=ax2)
    ax2.set_title('Clusters CAH (Frequency vs Monetary)')
    st.pyplot(fig2)

if st.checkbox("Afficher le dendrogramme (CAH)"):
    fig_d, ax_d = plt.subplots(figsize=(12, 5))
    dendrogram(linkage_matrix, truncate_mode='lastp', p=20, leaf_rotation=45., leaf_font_size=12.)
    st.pyplot(fig_d)
st.subheader("🧠 Analyse des segments par cluster")

st.markdown("### Moyennes des variables RFM par cluster (KMeans)")
cluster_analysis_kmeans = rfm.groupby("KMeans_Cluster")[['Recency', 'Frequency', 'Monetary']].mean().round(2)
st.dataframe(cluster_analysis_kmeans)

st.markdown("### Moyennes des variables RFM par cluster (CAH)")
cluster_analysis_cah = rfm.groupby("CAH_Cluster")[['Recency', 'Frequency', 'Monetary']].mean().round(2)
st.dataframe(cluster_analysis_cah)
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

st.subheader("🛒 Analyse des règles d'association (Apriori)")

# Préparer les données : une liste de paniers (transactions)
st.write("Préparation des transactions client...")
basket_df = df_clean.groupby(['InvoiceNo'])['Description'].apply(list).reset_index(name='Items')

# Encodage des transactions
te = TransactionEncoder()
te_ary = te.fit(basket_df['Items']).transform(basket_df['Items'])
basket_encoded = pd.DataFrame(te_ary, columns=te.columns_)

# Extraction des itemsets fréquents
min_support = st.slider("Support minimum :", 0.001, 0.05, 0.01, 0.001)
frequent_itemsets = apriori(basket_encoded, min_support=min_support, use_colnames=True)

if frequent_itemsets.empty:
    st.warning("Aucun itemset fréquent trouvé avec ce niveau de support.")
else:
    st.write("Itemsets fréquents trouvés :", frequent_itemsets.shape[0])
    st.dataframe(frequent_itemsets.sort_values(by="support", ascending=False).head(10))

    # Génération des règles d'association
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

    st.subheader("📐 Règles d'association")
    st.write("Nombre de règles générées :", rules.shape[0])

    # Afficher les principales règles
    st.dataframe(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].sort_values(by='lift', ascending=False).head(10))

    # Stratégies de cross-selling
    st.subheader("💡 Recommandations de cross-selling")
    for _, row in rules.sort_values(by='lift', ascending=False).head(5).iterrows():
        st.markdown(f"👉 Si un client achète **{', '.join(row['antecedents'])}**, recommandez **{', '.join(row['consequents'])}** (Lift = {row['lift']:.2f}, Confiance = {row['confidence']:.2f})")
import networkx as nx
import matplotlib.pyplot as plt

st.subheader("🔗 Visualisation des règles d'association")

# Filtrage optionnel pour limiter le nombre de règles affichées
top_n = st.slider("Nombre de règles à afficher :", 5, 50, 10)

# Garder les règles avec un lift élevé pour une visualisation plus pertinente
rules_to_plot = rules.sort_values(by='lift', ascending=False).head(top_n)

# Création du graphe
G = nx.DiGraph()

for _, row in rules_to_plot.iterrows():
    for antecedent in row['antecedents']:
        for consequent in row['consequents']:
            G.add_edge(antecedent, consequent, weight=row['lift'], label=f"{row['confidence']:.2f}")

# Dessin du graphe
fig, ax = plt.subplots(figsize=(12, 8))
pos = nx.spring_layout(G, k=0.7)

# Arêtes avec labels de confiance
edges = G.edges(data=True)
nx.draw(G, pos, with_labels=True, node_size=3000, node_color='skyblue', font_size=10, font_weight='bold', arrows=True)
nx.draw_networkx_edge_labels(G, pos, edge_labels={(u, v): d['label'] for u, v, d in edges}, font_color='red')

st.pyplot(fig)
import streamlit as st

st.markdown("## 🎯 Recommandations Business")

# Onglets pour organiser les recommandations
tab1, tab2, tab3 = st.tabs(["📣 Marketing Ciblé", "🛍️ Catalogue Produit", "🤝 Fidélisation Client"])

with tab1:
    st.markdown("### 1️⃣ Stratégies marketing ciblées par segment RFM")
    st.markdown("""
    | Segment Client        | Caractéristiques                                      | Recommandations Marketing |
    |-----------------------|--------------------------------------------------------|---------------------------|
    | **Champions**         | Récents, fréquents, achètent beaucoup                 | Offres exclusives VIP, avant-premières, ambassadeurs |
    | **Loyal Customers**   | Achats réguliers, valeur importante                   | Récompenses fidélité, abonnements, réductions personnalisées |
    | **Potential Loyalist**| Nouveaux clients actifs                               | Campagnes de bienvenue, cadeau pour 2ᵉ achat, emails de suivi |
    | **At Risk**           | Clients inactifs depuis un moment                     | Offres de réactivation, email "on vous manque", réduction temporaire |
    | **Lost**              | Très inactifs, faibles montants                       | Enquêtes satisfaction, dernière offre choc, ciblage pub réseaux |
    """)

with tab2:
    st.markdown("### 2️⃣ Aménagements du catalogue produit")
    st.markdown("""
    - 🛒 **Créer des bundles** de produits souvent achetés ensemble (ex : `{P1} → {P2}`)
    - 🔍 **Optimiser le placement** des produits associés (site / boutique)
    - ✨ **Ajout de recommandations intelligentes** : "vous aimerez aussi…"
    - 📉 **Réagir sur les produits peu vendus ou peu associés** : réductions, tests A/B, suppression si nécessaire
    """)

with tab3:
    st.markdown("### 3️⃣ Améliorations pour la fidélisation client")
    st.markdown("""
    - 💬 **Communication personnalisée** par email selon RFM
    - 🏆 **Programme de fidélité** : points, badges, accès VIP
    - 📱 **Amélioration de l’expérience utilisateur** sur mobile & web
    - 🎁 **Cadeaux & surprises** : anniversaire, 5ᵉ commande, etc.
    - 📦 **Optimisation de la logistique** : livraison rapide, retours faciles
    """)
st.markdown("## ✅ Conclusion de l'Analyse")

st.success("""
Cette analyse du dataset **Online Retail** a permis de dégager des **informations clés sur le comportement des clients** et les dynamiques d’achat. Voici les principaux enseignements :

- 📊 **Segmentation RFM** : Une segmentation efficace a permis d’identifier les segments prioritaires comme les *Champions* et les *Clients Fidèles*, ainsi que les segments à réengager.
- 🧠 **Analyse des règles d’association** : Grâce à l'algorithme Apriori, nous avons mis en évidence des **patterns d'achat fréquents** utiles pour le cross-selling et l’optimisation du catalogue.
- 🚀 **Recommandations Business** : Des actions concrètes sont proposées pour améliorer le **marketing ciblé**, le **catalogue produit** et la **fidélisation des clients**.

---

🔄 Ce tableau de bord peut être enrichi avec :
- Un suivi en temps réel des KPIs (valeur vie client, taux de réachat…)
- L’intégration d’un modèle de recommandation produit plus avancé
- Une interface d’administration pour gérer dynamiquement les campagnes

---

🎯 **Prochaine étape ?**
Mettre en œuvre les recommandations et mesurer leur impact pour créer une **expérience client personnalisée et durable**.

""")

