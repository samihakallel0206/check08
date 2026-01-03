# =========================
# IMPORTS
# =========================

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import sys


# =========================
# PREPARE DOCUMENT CORPUS
# =========================

corpus = [
    "Artificial Intelligence is transforming industries.",
    "FAISS enables efficient vector similarity search.",
    "Machine learning models require high-quality data.",
    "Python is widely used for data science tasks."
]

print("Corpus loaded with", len(corpus), "documents")


# =========================
# GENERATE EMBEDDINGS
# =========================

# Load pre-trained embedding model (with basic error handling)
try:
    model = SentenceTransformer("all-MiniLM-L6-v2")
except Exception as e:
    print("Error loading embedding model:", e)
    sys.exit(1)

# Convert documents into vectors
if len(corpus) == 0:
    print("Corpus is empty - nothing to index")
    sys.exit(1)

embeddings = model.encode(corpus, convert_to_numpy=True)
embeddings = np.asarray(embeddings)

# Ensure embeddings are float32 and contiguous (required by faiss)
if embeddings.dtype != np.float32:
    embeddings = embeddings.astype("float32")
embeddings = np.ascontiguousarray(embeddings)

print("Embeddings shape:", embeddings.shape)


# =========================
# BUILD FAISS INDEX
# =========================

# Dimension of embeddings
# Dimension of embeddings
d = embeddings.shape[1]

# Choose similarity metric: use cosine (via inner product on normalized vectors) or L2
use_cosine = True

if use_cosine:
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(d)
else:
    index = faiss.IndexFlatL2(d)

# Add vectors to the index
try:
    index.add(embeddings)
except Exception as e:
    print("Error adding vectors to FAISS index:", e)
    sys.exit(1)

print("FAISS index contains", index.ntotal, "vectors")


# =========================
# TEST RETRIEVAL
# =========================

query = "How can I use AI in industry?"

# Embed the query and prepare as float32 contiguous array
query_vector = model.encode([query], convert_to_numpy=True)
query_vector = np.asarray(query_vector)
if query_vector.dtype != np.float32:
    query_vector = query_vector.astype("float32")
query_vector = np.ascontiguousarray(query_vector)

if use_cosine:
    faiss.normalize_L2(query_vector)

# Choose k safely
k = min(2, int(index.ntotal))

if k <= 0:
    print("Index is empty - no results")
    sys.exit(1)

# Search top k results
try:
    D, I = index.search(query_vector, k=k)
except Exception as e:
    print("Error during FAISS search:", e)
    sys.exit(1)

print("\nQuery:", query)
print("Top Results (distance, document):")
for dist, idx in zip(D[0], I[0]):
    print("-", dist, ",", corpus[idx])
