# 🎬 Movie Recommendation System

**Description:** Recommend movies based on genre and similarity between selected movies.

## 1. Abstract
With thousands of movies available, users struggle to decide what to watch. This project
builds a **content-based recommender** that suggests movies similar to the ones a user
selects, using two signals: **genre similarity** and **plot (description) similarity**.

## 2. Features
- Select one or many movies you like -> get top-N similar movies
- Filter results by genre (must contain all chosen genres)
- Browse movies by genre only
- Adjustable weight between genre and plot similarity
- Command-line tool and Streamlit web app
- Unit tests and a simple evaluation metric

## 3. How it works
| Step | Technique |
|------|-----------|
| Genre vectors | Multi-hot encoding of genres (`CountVectorizer`, binary) |
| Plot vectors | TF-IDF (unigrams + bigrams, English stop words removed) on the overview |
| Similarity | Cosine similarity between vectors |
| Final score | `w * genre_sim + (1 - w) * plot_sim` (default `w = 0.6`) |
| Multiple selections | Average the score across all selected movies |

Cosine similarity between two vectors **A** and **B**: `cos(θ) = (A·B) / (‖A‖ ‖B‖)`

## 4. Project structure
```
movie_recommender/
├── app.py              # Streamlit web app
├── cli.py              # Command-line interface
├── recommender.py      # Core recommendation engine
├── data/movies.csv     # Dataset (title, year, genres, overview)
├── tests/test_recommender.py
├── requirements.txt
└── README.md
```

## 5. Setup & run
```bash
pip install -r requirements.txt

# Web app
streamlit run app.py

# Command line
python cli.py -m "Inception" "The Matrix" -n 5
python cli.py -m "Toy Story" -g Family
python cli.py -g Horror Thriller
python cli.py --list-genres
python cli.py --evaluate

# Tests
pytest
```

## 6. Using in Python
```python
from recommender import MovieRecommender
rec = MovieRecommender()
rec.recommend(["Inception", "The Matrix"], top_n=5, genres=["Sci-Fi"])
```

## 7. Sample output
```
Selected: Inception, The Matrix
Star Wars: A New Hope   Action|Adventure|Sci-Fi
Iron Man                Action|Adventure|Sci-Fi
Black Panther           Action|Adventure|Sci-Fi
Mad Max: Fury Road      Action|Adventure|Sci-Fi
Die Hard                Action|Thriller
```

## 8. Evaluation
`python cli.py --evaluate` reports **genre precision@k**: the share of recommendations that
share at least one genre with the source movie. This is a lenient sanity check; for a stronger
evaluation, collect user ratings and compute precision/recall against liked movies.

## 9. Limitations
- Content-based only: it ignores other users' behaviour (no collaborative filtering)
- The bundled dataset is small (73 movies) with short overviews, so plot similarity is weak
- No cold-start handling for brand-new users beyond the movies they select

## 10. Future work
- Use the full **MovieLens** dataset (CSV from grouplens.org) or TMDB data: just replace
  `data/movies.csv` keeping the columns `title,year,genres,overview`
- Add cast/director features and sentence embeddings (e.g. SBERT) for better plot similarity
- Hybrid model combining collaborative filtering with this content-based approach
- Movie posters via the TMDB API; user accounts and watch history

## 11. Tech stack
Python · pandas · NumPy · scikit-learn · Streamlit
