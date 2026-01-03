README
======

But minimal instructions in French:

Installation
------------
Recommandé: créer un environnement virtuel puis installer les dépendances:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Note (Windows): si `pip install faiss-cpu` échoue, installez via conda:

```bash
conda install -c conda-forge faiss-cpu
```

Exécution
---------

```bash
python main.py
```

Remarques
--------
- Le script `main.py` utilise `sentence-transformers` pour générer des embeddings et `faiss` pour la recherche vectorielle.
- Si vous traitez un grand corpus, remplacez `IndexFlat*` par un index approximatif (IVF/HNSW) pour l'évolutivité.
