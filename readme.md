# SciSearch – Moteur de Recherche Sémantique Local pour arXiv


## Fonctionnalités

| Fonctionnalité | Description |
|---------------|-----------|
| **Recherche hybride** | Sémantique (ChromaDB + embeddings) + lexicale (BM25) |
| **Expansion de requête** | Gemma (`gemma:2b`) reformule automatiquement ta recherche |
| **Filtrage à facettes** | Année, catégorie (cs.LG, stat.ML...), auteur |
| **Synthèse IA** | Résumé automatique des meilleurs résultats |
| **Chunks audités** | Tous les textes nettoyés sauvegardés dans `processed/` |
| **Visualisations** | Tendances temporelles, graphe de co-auteurs |

---

## Installation (5 minutes)

### 1. Prérequis
```bash
# Python 3.10+
pip install --upgrade pip
```

### 2. Cloner le projet
```bash
git clone https://github.com/ton-pseudo/SciSearch-Arxiv.git
cd SciSearch-Arxiv
```

### 3. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 4. Démarrer Ollama
```bash
ollama serve
```

### 5. Télécharger les modèles
```bash
ollama pull nomic-embed-text
ollama pull gemma:2b
```

### 6. Ingestion (une seule fois)
```bash
python src/ingestion.py
```

### 7. Lancer l’interface
```bash
streamlit run app.py
```

---
