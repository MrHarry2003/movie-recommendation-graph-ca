# Movie Recommendation System using Graph AI (Neo4j + GDS)

A movie recommender built on the Neo4j *recommendations* example graph, following the six CRISP-DM stages. It compares content-based filtering, collaborative filtering, graph embeddings (FastRP + KNN) and a hybrid model that also uses PageRank, all evaluated with a time-based split.

---

## Contents
1. [Business Understanding](#1-business-understanding)
2. [Data Understanding](#2-data-understanding)
3. [Data Preparation](#3-data-preparation)
4. [Modelling](#4-modelling)
5. [Evaluation](#5-evaluation)
6. [Deployment](#6-deployment)
7. [How to run](#how-to-run)
8. [Repository structure](#repository-structure)

---

## Project pipeline

```mermaid
flowchart LR
    A["Neo4j recommendations dump"] --> B["Neo4j Desktop 5.26 + GDS"]
    B --> C["Exploratory analysis with Py2Neo"]
    C --> D["Time-based split: TRAIN, VAL, TEST, LIKED"]
    D --> E1["Content-based: Node Similarity"]
    D --> E2["Collaborative: Node Similarity on LIKED"]
    D --> E3["FastRP embeddings + KNN"]
    D --> E4["PageRank"]
    E1 --> F["Hybrid: weighted scores tuned on VAL"]
    E2 --> F
    E3 --> F
    E4 --> F
    F --> G["Final evaluation on TEST"]
    G --> H["recommend_movies function"]
```

---

## 1. Business Understanding

**Domain.** Streaming platforms offer thousands of movies, so users struggle to choose. A recommender suggests movies a user is likely to enjoy.

**Business problem.** Which unseen movies should we recommend to a given user, and why?

**Why a graph?** Users, movies, actors, directors and genres are highly connected. A graph lets us follow these connections directly and explain each recommendation.

**Objectives**
- Explore user rating behaviour and movie relationships.
- Recommend movies using similar users and similar content.
- Use graph algorithms and embeddings to improve recommendations.

**Success criteria**
- Recommended movies match what the user later liked (Precision@K, Recall@K, NDCG@K).
- Performs better than recommending popular movies.
- Each recommendation can be explained.

---

## 2. Data Understanding

**Source:** [Neo4j recommendations example graph](https://github.com/neo4j-graph-examples/recommendations) (MovieLens-style ratings with movie metadata), loaded from the dump file into Neo4j Desktop.

It is a **property graph**: nodes and relationships carry labels/types and properties. Together with the connections between actors, directors, genres and movies, it forms a **knowledge graph** of the movie domain.

```mermaid
flowchart LR
    U["User"] -->|"RATED (rating, timestamp)"| M["Movie"]
    A["Actor"] -->|ACTED_IN| M
    D["Director"] -->|DIRECTED| M
    M -->|IN_GENRE| G["Genre"]
```

**Exploratory analysis (Python + Py2Neo)** covered:
- Node and relationship counts
- Rating distribution
- Ratings per user and per movie (long-tail behaviour)
- Most common genres
- Missing values (all below 1% per column)

---

## 3. Data Preparation

All preparation was done in Cypher inside Neo4j, because the graph algorithms read from the database.

- The placeholder genre "(no genres listed)" was removed (it would link unrelated movies).
- Missing values were below 1% per column, so no movies were dropped.
- Each user's ratings were **split by time** to avoid data leakage:

```mermaid
flowchart LR
    T["Oldest 70%: TRAIN"] --> V["Next 10%: VAL"] --> S["Newest 20%: TEST"]
```

| Relationship | Count |
|---|---|
| `RATED` (all) | 100,004 |
| `TRAIN` | 70,298 |
| `VAL` | 9,953 |
| `TEST` | 19,753 |
| `LIKED` (TRAIN with rating ≥ 4) | 37,298 |

Algorithms use only `TRAIN` and `LIKED`. `VAL` is used for tuning and `TEST` only for the final score.

---

## 4. Modelling

Recommendations are always K = 10 unseen movies per user.

| Model | Idea | How |
|---|---|---|
| Popularity (baseline) | Recommend what most users liked | Count of `LIKED` in training |
| Content-based | Movies similar to ones the user liked | GDS Node Similarity (Jaccard) on genres, actors, directors, stored as `SIMILAR_CONTENT` |
| Collaborative filtering | Movies liked by users with similar taste | GDS Node Similarity on `User-[:LIKED]->Movie`, stored as `SIMILAR_USER` |
| FastRP + KNN | Similar users via graph embeddings | FastRP (128 dimensions) on behaviour plus content, then KNN, stored as `SIMILAR_USER_EMB` |
| Hybrid | Combine all signals | Weighted sum of normalised CF, embedding and content scores plus PageRank; weights tuned by grid search on `VAL` |

**Graph algorithms for insight**
- **PageRank** scores movie importance (used as a hybrid signal).
- **Louvain** finds communities of users with similar taste (modularity ≈ 0.48).

---

## 5. Evaluation

Metrics: **Precision@10**, **Recall@10**, **NDCG@10**, against movies each user rated 4 or higher in the held-out period.

Final results on the **test set**:

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|
| Popularity | 0.051 | 0.054 | 0.066 |
| Content-based | 0.011 | 0.009 | 0.012 |
| Collaborative | 0.069 | 0.074 | 0.089 |
| FastRP + KNN | 0.066 | 0.074 | 0.087 |
| **Hybrid** | **0.070** | **0.077** | **0.091** |

**Findings**
- The hybrid model performed best, improving on the popularity baseline by roughly 38-42%.
- Its gain over plain collaborative filtering is small (about 2-4%), so most of the value comes from behavioural signals.
- Content similarity alone was below the baseline: it ignores whether a movie is generally liked.
- FastRP + KNN performed close to collaborative filtering on this small dataset.

**Limitations:** a single dataset, no statistical significance testing, offline metrics only, and a small gain from the hybrid.

---

## 6. Deployment

The final model is wrapped in `recommend_movies(user_id, k)`, which returns the top-K unseen movies with title, year and genres.

```mermaid
flowchart LR
    R["New ratings"] --> J["Scheduled job: rebuild projections, FastRP, KNN, similarity, PageRank"]
    J --> N[("Neo4j: precomputed similarity links")]
    N --> API["REST API: recommend(user_id)"]
    API --> APP["Streaming app"]
    APP --> M["Monitoring: Precision@K, NDCG@K, CTR"]
    M --> J
```

- **Serving:** expose the function as a REST API reading precomputed relationships in Neo4j for fast responses.
- **Refresh:** re-run the pipeline on a schedule (e.g. nightly).
- **Cold start:** new users receive popular movies until they have rated enough; new movies are recommended through content similarity.
- **Monitoring and experimentation:** track metrics and click-through rate, and A/B test against the baseline before a full rollout.
- **AI context:** the graph and embeddings can feed an LLM assistant (graph-based retrieval) that explains recommendations in natural language.

---

## How to run

1. Install Python 3.10 and create a virtual environment:
   ```bash
   py -3.10 -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Download `recommendations-embeddings-aligned-5.26.dump` from the [Neo4j recommendations repo](https://github.com/neo4j-graph-examples/recommendations) and load it into a **Neo4j Desktop 5.26** instance.
3. Install the **Graph Data Science** plugin in that instance and restart it.
4. Create a `.env` file (never commit it):
   ```
   NEO4J_URI=bolt://127.0.0.1:7687
   NEO4J_USER=neo4j
   NEO4J_PASSWORD=your_password
   ```
5. Run `notebook.ipynb` from top to bottom.

> Py2Neo is no longer maintained, so the pinned version `py2neo==2021.2.4` is used, and `bolt://` (not `neo4j://`) must be used for the connection.

## Repository structure

```
movie-recommendation-graph-ca/
├── notebook.ipynb      # full CRISP-DM analysis and models
├── requirements.txt
├── README.md
└── .gitignore          # venv, .env, *.dump
```

## References

- Neo4j recommendations example graph: https://github.com/neo4j-graph-examples/recommendations
- Neo4j Graph Data Science documentation: https://neo4j.com/docs/graph-data-science/current/
- Neo4j recommendations Browser guide: https://guides.neo4j.com/sandbox/recommendations/index.html