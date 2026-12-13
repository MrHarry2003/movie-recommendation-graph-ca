# Movie Recommendation System using Graph AI

## 1. Business Understanding

### Domain
Streaming platforms offer thousands of movies, so users struggle to choose.
A recommendation system suggests movies a user is likely to enjoy.

### Business Problem
Which unseen movies should we recommend to a given user, and why?

### Why a Graph?
Users, movies, actors, directors and genres are highly connected. A graph
lets us follow these connections directly and explain each recommendation.

### Objectives
- Explore user rating behaviour and movie relationships
- Recommend movies using similar users and similar content
- Use graph algorithms and embeddings to improve recommendations

### Success Criteria
- Recommendations rank movies the user actually liked (Precision@K, Recall@K)
- Performs better than simply recommending popular movies
- Each recommendation can be explained