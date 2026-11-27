# COVIDSearch: Hybrid Retrieval for COVID-19 Research Literature

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence--Transformers-all--MiniLM--L6--v2-FF6F00?style=flat-square)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)
![nDCG@10](https://img.shields.io/badge/nDCG%4010-0.648-2ea44f?style=flat-square)
![Dataset](https://img.shields.io/badge/Dataset-TREC--COVID%20%2F%20CORD--19-blue?style=flat-square)

A search engine for COVID-19 scientific papers that combines **lexical search (TF-IDF, Okapi BM25)** with **dense semantic search (Sentence Transformers)** and merges them using **Reciprocal Rank Fusion (RRF)**. It is evaluated on the official **TREC-COVID** benchmark built on the CORD-19 dataset.

## Highlights

- **Reached nDCG@10 of 0.648 and P@10 of 0.752** across all 50 official TREC-COVID topics by fusing BM25 and dense rankings with Reciprocal Rank Fusion (k = 60).
- **Outperformed the standalone dense retriever by 55.9% (nDCG@10)** by combining it with BM25, so that exact medical terms and paraphrased concepts are both handled.
- **Improved nDCG@10 by a further 2.25% (to 0.662)** with a 3-way fusion of TF-IDF, BM25 and dense rankings.
- **Kept search latency under 20 ms over 10,000 papers** by moving metadata to SQLite, memory-mapping vectors and precomputing embeddings.
- **Evaluated against 66,336 expert relevance judgments** using P@10, Recall@100, MAP, nDCG@10 and 11-point precision-recall curves.

## Results

Evaluated on 50 TREC-COVID topics, retrieving the top 100 documents per query.

| Model | P@10 | Recall@100 | MAP | nDCG@10 |
|---|---|---|---|---|
| TF-IDF (vector space) | 0.622 | 0.116 | 0.081 | 0.509 |
| Okapi BM25 (k1 = 1.5, b = 0.75) | **0.782** | **0.125** | **0.096** | 0.645 |
| Dense (all-MiniLM-L6-v2) | 0.474 | 0.077 | 0.048 | 0.416 |
| **Hybrid RRF (BM25 + Dense)** | 0.752 | 0.112 | 0.082 | **0.648** |

**Why hybrid?** BM25 and the dense model fail on different queries:

| Query | BM25 nDCG@10 | Dense nDCG@10 | Hybrid nDCG@10 | What happened |
|---|---|---|---|---|
| "how long does coronavirus survive on surfaces" | 0.364 | **0.698** | 0.665 | Relevant papers say "fomite stability", not "survive"; only the dense model matched the meaning |
| "coronavirus hypertension" | **0.956** | 0.163 | 0.788 | The dense model blurred "hypertension" into general cardiac terms; BM25 matched the exact term |

RRF combines both rankings, so it performs well on both kinds of query without any score tuning.

## Ablation studies

| Experiment | nDCG@10 | Change |
|---|---|---|
| BM25 baseline (stemming + stop-word removal) | 0.645 | – |
| BM25 with full question as query | 0.674 | +4.6% |
| Dense with full question as query | 0.618 | **+48.7%** |
| 3-way RRF (TF-IDF + BM25 + Dense) | 0.662 | +2.3% vs 2-way RRF |

The RRF constant was tested at k = 1, 10, 30, 60 and 100. Results were stable from k = 30 upwards (0.648–0.656).

## How it works

```text
Query
 ├─► Preprocess (lowercase, tokenize, stop words, Porter stemming)
 │     ├─► TF-IDF ranking ──┐
 │     └─► BM25 ranking ────┤
 └─► Sentence Transformer   │
       (384-d embedding)    │
       └─► Dense ranking ───┤
                            ▼
              Reciprocal Rank Fusion
          score(d) = Σ 1 / (60 + rank_m(d))
                            ▼
               Top-k papers (metadata from SQLite)
```

1. **Preprocessing:** title and abstract are lowercased, cleaned, tokenized, filtered with NLTK stop words and stemmed with the Porter stemmer.
2. **Lexical retrieval:** an inverted index (34,428 terms) supports TF-IDF scoring and Okapi BM25 scoring.
3. **Dense retrieval:** `all-MiniLM-L6-v2` encodes papers and queries into 384-dimensional normalized vectors, scored by cosine similarity.
4. **Fusion:** Reciprocal Rank Fusion merges the ranked lists using only rank positions, so no score normalization is needed.

## Dataset

| Property | Value |
|---|---|
| Benchmark | TREC-COVID (NIST, NLM, AI2) on CORD-19 |
| Indexed papers | 10,000 (title + abstract) |
| Topics | 50 official topics |
| Relevance judgments | 66,336 (21.4% highly relevant, 15.8% partially relevant) |
| Average document length | 136 tokens after cleaning |

## Tech stack

Python · NLTK · Sentence Transformers · NumPy · SQLite

## Future work

- Replace the general-purpose encoder with biomedical models such as SPECTER2 or BioLinkBERT
- Add a cross-encoder re-ranking stage on the top 50 hybrid results
- Use FAISS HNSW indexing to scale dense search to millions of papers

## Team

Built as the Information Retrieval (CS4144) course project at Manipal University Jaipur by:

- **Rahul Anand**
- Pushkar Punit Mishra
- Raajas Bhatt

## References

- Robertson & Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.*
- Reimers & Gurevych (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP.
- Cormack, Clarke & Büttcher (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* SIGIR.
- Voorhees et al. (2020). *TREC-COVID: Constructing a Pandemic Information Retrieval Test Collection.* SIGIR Forum.
