# SunuAir - Prédiction de Qualité de l'Air

Une application intelligente pour prédire la qualité de l'air en utilisant le machine learning et le clustering KMeans.

## 📋 Vue d'ensemble

**SunuAir** est une application qui analyse les mesures de polluants atmosphériques et prédit le niveau de qualité de l'air (mauvaise, moyenne ou bonne) en utilisant un modèle de clustering KMeans entraîné sur un ensemble de données historiques.

### Fonctionnalités principales

- ✅ **Interface interactive** via Gradio pour tester les prédictions en temps réel
- ✅ **Clustering automatique** avec classification en 3 catégories de qualité
- ✅ **Nettoyage robuste des données** avec gestion des formats numériques européens (virgule/point)
- ✅ **Pipeline de machine learning** optimisé avec normalisation des données
- ✅ **Prédictions instantanées** avec centre du cluster

## 🏗️ Architecture du projet

```
SunuAir/
├── App.py                          # Point d'entrée principal - Interface Gradio
├── model.py                        # Logique ML (chargement, nettoyage, entraînement, prédiction)
├── main.py                         # Alternative d'exécution
├── model.ipynb                     # Notebook prototype du modèle
├── pyproject.toml                  # Configuration du projet et dépendances
├── requirements.txt                # Dépendances pip
├── data/
│   ├── AirQuality.csv             # Dataset principal avec mesures de polluants
│   └── AirQualityUCI.csv          # Dataset alternatif
└── notebooks/
    ├── index.ipynb                # Notebook d'index
    └── SunuAir.ipynb              # Notebook d'exploration et analyse
```

## 🔬 Fonctionnement technique

### Données et mesures

Le projet utilise **13 variables de pollution et météorologiques**:

| Catégorie               | Variables                                                                                                         |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| **Polluants**      | CO(GT), PT08.S1(CO), NMHC(GT), C6H6(GT), PT08.S2(NMHC), NOx(GT), PT08.S3(NOx), NO2(GT), PT08.S4(NO2), PT08.S5(O3) |
| **Météorologie** | T (Température °C), RH (Humidité relative %), AH (Humidité absolue g/m³)                                     |

### Pipeline du modèle

```
Données brutes (CSV)
    ↓
[Nettoyage des données]
  - Suppression colonnes inutiles
  - Parsing des nombres (formats européens)
  - Suppression valeurs manquantes
    ↓
[Normalisation (StandardScaler)]
    ↓
[Clustering KMeans - 3 clusters]
    ↓
[Classification de qualité]
  - Cluster 0: Qualité MAUVAISE
  - Cluster 1: Qualité MOYENNE
  - Cluster 2: Qualité BONNE
```

### Résultats de prédiction

L'application retourne:

- **ID du cluster** prédit (0, 1 ou 2)
- **Message de qualité** correspondant
- **Centre du cluster** (valeurs normalisées, arrondies à 3 décimales)

## 🚀 Guide d'installation et utilisation

### Prérequis

- Python >= 3.13
- pip ou uv (gestionnaire de paquets)

### Installation

#### Option 1: Avec `uv` (recommandé)

```bash
# Cloner ou naviguer dans le répertoire
cd SunuAir

# Installer uv (si ce n'est pas déjà fait)
	# Installation rapide
	curl -LsSf https://astral.sh/uv/install.sh | sh
	# Ou via pip
	pip install uv


# Installer dans un environnement virtuel
uv sync
```

#### Option 2: Avec pip et venv

```bash
cd SunuAir

# Créer un environnement virtuel
python -m venv .venv

# Activer l'environnement
# Windows:
.\.venv\Scripts\Activate.ps1
# ou
.\.venv\Scripts\activate.bat
# Linux/Mac:
source .venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt
```

### Lancer l'application

```bash
# Démarrer l'interface Gradio
python App.py

# ou 
uv run python App.py
```

L'interface sera accessible sur `http://localhost:7860` dans votre navigateur.

### Utilisation de l'interface

1. **Entrez les mesures** des polluants et conditions météorologiques
2. **Cliquez sur "Submit"** pour prédire la qualité
3. **Consultez le résultat**:
   - Classification de qualité
   - ID du cluster prédit
   - Caractéristiques du centre du cluster

### Valeurs par défaut proposées

L'interface propose des valeurs de départ:

- CO(GT): 2.0 ppm
- PT08.S1(CO): 1300 µV
- NMHC(GT): 100 µg/m³
- C6H6(GT): 10 µg/m³
- ... (et 9 autres mesures)
- Température: 15°C
- Humidité: 50%
- Humidité absolue: 0.75 g/m³

## 📦 Dépendances principales

```
numpy>=2.4.6           # Calculs numériques
pandas>=3.0.3          # Manipulation de données
scikit-learn>=1.9.0    # Machine learning (KMeans)
matplotlib>=3.11.0     # Visualisation
seaborn>=0.13.2        # Visualisation avancée
gradio>=6.19.0         # Interface web interactive
missingno>=0.5.2       # Analyse de données manquantes
```

Voir `requirements.txt` pour la liste complète.

## 📊 Analyse des données

Des notebooks Jupyter sont disponibles pour explorer et analyser le dataset:

- **notebooks/SunuAir.ipynb** - Exploration complète des données et du modèle
- **model.ipynb** - Prototype et expérimentation du modèle
- **notebooks/index.ipynb** - Index des notebooks

## 🔧 Structure du code

### App.py - Interface principale

```python
create_gradio_interface()
  ├── Charge les données
  ├── Nettoie les données
  ├── Entraîne le modèle KMeans
  └── Crée l'interface Gradio avec 13 inputs
```

### model.py - Logique ML

**Fonctions clés:**

- `load_data(path)` - Charge CSV avec séparateur `;`
- `clean_data(df)` - Nettoie et formate les données
- `build_pipeline(n_clusters)` - Crée le pipeline ML
- `train_model(df, feature_names, n_clusters)` - Entraîne le modèle
- `predict_cluster(model, values)` - Effectue une prédiction
- `parse_euro_number(value)` - Parse les nombres au format européen

## 📈 Exemple d'utilisation programmatique

```python
from model import load_data, clean_data, train_model, predict_cluster

# Charger et préparer les données
df = load_data()
df_clean = clean_data(df)

# Entraîner le modèle
model, features = train_model(df_clean, n_clusters=3)

# Faire une prédiction
measurements = [2.0, 1300, 100, 10, 1000, 150, 1000, 100, 1600, 1000, 15, 50, 0.75]
cluster_id, cluster_center = predict_cluster(model, measurements)

print(f"Cluster prédit: {cluster_id}")
print(f"Centre du cluster: {cluster_center}")
```

## 🎯 Cas d'usage

- **Surveillance de la qualité de l'air** en temps réel
- **Analyse environnementale** et aide à la décision
- **Prédiction des conditions** polluantes
- **Recherche** en sciences atmosphériques
- **Éducation** et formation en machine learning

## 🐛 Troubleshooting

### L'interface Gradio ne se lance pas

```bash
# Vérifier que les dépendances sont correctement installées
pip list | grep -i gradio

# Réinstaller si nécessaire
pip install --upgrade gradio
```

### Erreur "Fichier CSV non trouvé"

Assurez-vous que le fichier `data/AirQuality.csv` existe. Par défaut, l'application cherche:

```
{répertoire du projet}/data/AirQuality.csv
```

### Valeurs manquantes ou NaN

Le nettoyage des données supprime automatiquement les lignes avec valeurs manquantes. Si trop de données sont perdues:

- Vérifier le fichier source CSV
- Modifier la stratégie de nettoyage dans `clean_data()`

## 📝 Notes de développement

- **Version Python**: Optimisée pour Python 3.13+
- **Version des dépendances**: Voir `pyproject.toml` pour les versions exactes
- **Gestion des données manquantes**: Utilise `.dropna()` (suppression stricte)
- **Format numérique**: Supporte les formats `1.000,50` et `1000.50`

## 🤝 Contribution

Pour contribuer au projet:

1. Créer une branche feature
2. Effectuer vos modifications
3. Tester avec les notebooks
4. Commiter vos changements

## 📄 Licence

À définir prochainement

## 📧 Contact et support

Projet SunuAir - 2026
