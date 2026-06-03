# NLP - GloVe Word Embeddings & Spam Classification

Two-part NLP assignment: (1) exploring GloVe word embeddings via vector arithmetic and analogy solving, and (2) building an SMS spam/ham classifier using mean-pooled GloVe features with Gaussian Naive Bayes. Demonstrates how pretrained embeddings encode semantic relationships and transfer to downstream text classification.

---

## Dataset

- **Spam classifier:** `spam.csv` — 5,572 SMS messages (4,457 ham / 1,115 spam)
- **Split:** 80% train (4,457) / 20% test (1,115)
- **Embeddings:** GloVe 6B 50d (`glove.6B.50d.txt`) — 400,000 words × 50 dimensions

---

## Pipeline

### Part 1 - Embedding Exploration
- Load GloVe 6B 50d vectors
- Measure cosine similarity between word pairs
- Solve analogies via vector arithmetic (e.g., king − man + woman)
- Visualize 2D semantic clusters via PCA + StandardScaler

### Part 2 - Spam Classification
```
Text → Lowercase + Regex clean → NLTK tokenize → Stopword removal
    → GloVe lookup per token → Mean-pool to 50-dim vector
    → Gaussian Naive Bayes classifier
```

---

## Results

### Word Analogy (Vector Arithmetic)

| Analogy | Top Prediction | Cosine Similarity |
|---------|---------------|-------------------|
| king − man + woman | **queen** | 0.861 |
| princess − woman + man | **prince** | 0.828 |
| woman − adult + child | **mother** | 0.874 |

### Spam Classification

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Ham (0) | 0.98 | 0.91 | 0.94 |
| Spam (1) | 0.60 | 0.87 | 0.71 |
| **Overall Accuracy** | | | **0.90** |
| Weighted Avg F1 | | | 0.91 |

---

## Key Findings

- GloVe vector arithmetic correctly resolves gender, age, and role analogies — confirming rich semantic geometry in the embedding space
- Spam recall of 0.87 catches most spam, but precision of 0.60 produces false positives — a known limitation of mean-pooled embeddings with GNB on short, informal text
- PCA visualization confirms meaningful clustering of semantically related word groups in 2D projection

---

## Setup

```bash
pip install torch numpy matplotlib scikit-learn nltk
python -m nltk.downloader stopwords punkt
```

Download GloVe 6B embeddings from [nlp.stanford.edu/projects/glove](https://nlp.stanford.edu/projects/glove/) and extract `glove.6B.50d.txt` into the homework directory. Then open `nlp.ipynb`.
