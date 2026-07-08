
# Amazon Books Recommendation System

End-to-end collaborative filtering pipeline built on a 51M+ row Amazon Book Reviews dataset — from memory-efficient data ingestion through model evaluation, with a focus on identifying real-world data quality risks that a naive approach would miss.

## Overview

This project builds and evaluates a recommendation system using SVD-based matrix factorization, then goes a step further: it investigates *why* a model with strong RMSE can still produce poor recommendations in practice, using cold-start analysis, popularity bias auditing, and ranking-specific metrics (Precision@K, NDCG@K).

**Dataset:** [Amazon Book Reviews](https://nijianmo.github.io/amazon/index.html) (ratings-only, ~51M rows)

## Key Steps

**1. Memory-efficient data ingestion**
Implemented Reservoir Sampling from scratch to sample 10M rows from a 51M-row file *without loading it into memory* — reading line-by-line and maintaining a fixed-size reservoir with uniform sampling probability. Optimized the implementation with NumPy batch random generation for a significant speedup over the naive version.

**2. Data quality audit (before modeling — not after)**
- **45.4%** of users have exactly 1 rating → true cold-start users by definition
- **~10%** of ratings predate 2010 → temporal skew risk if train/test splits aren't handled carefully
- Ratings are heavily skewed toward 5 stars (median = 5.0) → flagged early that an RMSE-optimized model could trivially predict ~4.5 for everything and still score well, while producing useless rankings

**3. Trimming + popularity bias audit**
Applied a 3-stage trimming filter (temporal cutoff, minimum book ratings, top-20%-active-users), then quantified the fairness cost: trimming removed **100% of long-tail books** and **94.1% of popular books**, revealing that the filtering criteria were too aggressive — a finding visualized with a Lorenz curve of ratings concentration before/after trimming.

**4. SVD collaborative filtering**
Tuned SVD (via `scikit-surprise`) across three configurations; best model (`n_factors=150`) achieved:

| Metric | Score |
|---|---|
| RMSE | 0.8515 |
| Precision@10 | 0.1913 |
| NDCG@10 | 0.9105 |

**Key finding:** low RMSE alone does not guarantee good recommendations. Because the rating distribution is heavily skewed toward 5 stars, a model can minimize RMSE by predicting near the global mean for every item — without ever learning to *rank* items correctly for a user. This is why Precision@K and NDCG@K were added as complementary metrics.

**5. Cold-start breakdown**
Segmented users into Cold (1–5 ratings), Warm (6–20), and Active (21+) groups. Precision@10 for Cold users (0.14) was roughly **4x lower** than Active users (0.58) — a direct, mechanical consequence of SVD needing many observed ratings to move a user's latent vector away from its random initialization.

**6. SVD from scratch — 3 implementations benchmarked**
Implemented matrix factorization with explicit SGD updates (bias terms + latent factors) in three versions, benchmarked head-to-head:
- **NumPy baseline** (pure Python loop)
- **Numba JIT-compiled** version (compiles the SGD inner loop to machine code — fastest, since it eliminates per-iteration Python interpreter overhead)
- **PyTorch** version using `nn.Embedding` layers and autograd (best positioned to scale further on GPU with larger batch sizes)

## Tech Stack
`Python` · `pandas` · `NumPy` · `scikit-surprise` · `Numba` · `PyTorch` · `scipy.sparse` · `matplotlib` / `seaborn`

## Why This Project Matters
Most recommendation system tutorials stop at "minimize RMSE." This project was built around a different question: **what breaks when you deploy this in the real world?** Popularity bias, cold-start users, and misleading offline metrics are the actual failure modes production recommender systems face — this project measures each one directly rather than assuming they don't exist.

## Notebook
See [`Trang_DAS541_COS331_Final_Project.ipynb`](./Trang_DAS541_COS331_Final_Project.ipynb) for the full implementation, written interpretations, and benchmark results.
