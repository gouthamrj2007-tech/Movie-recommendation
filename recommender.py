"""
Movie Recommendation System
---------------------------
Recommends movies based on genre and similarity between selected movies.

Approach: content-based filtering.
  1. Genre similarity   -> multi-hot genre vectors compared with cosine similarity
  2. Plot similarity    -> TF-IDF on the movie overview compared with cosine similarity
  3. Final score        -> weighted mix of both:  w * genre + (1 - w) * plot
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path(__file__).parent / "data" / "movies.csv"


class MovieRecommender:
    def __init__(self, csv_path: str | Path = DATA_PATH, genre_weight: float = 0.6):
        if not 0 <= genre_weight <= 1:
            raise ValueError("genre_weight must be between 0 and 1")
        self.genre_weight = genre_weight
        self.df = pd.read_csv(csv_path).dropna(subset=["title"]).reset_index(drop=True)
        self.df["genres"] = self.df["genres"].fillna("")
        self.df["overview"] = self.df["overview"].fillna("")
        self.df["genre_list"] = self.df["genres"].apply(
            lambda g: [x.strip() for x in g.split("|") if x.strip()]
        )
        self._title_index = {t.lower(): i for i, t in enumerate(self.df["title"])}
        self._build_matrices()

    # ------------------------------------------------------------------ build
    def _build_matrices(self) -> None:
        genre_vec = CountVectorizer(
            tokenizer=lambda s: s.split("|"), token_pattern=None, lowercase=False, binary=True
        )
        genre_matrix = genre_vec.fit_transform(self.df["genres"])
        self.all_genres = sorted(genre_vec.vocabulary_.keys())
        self.genre_sim = cosine_similarity(genre_matrix)

        tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        plot_matrix = tfidf.fit_transform(self.df["overview"])
        self.plot_sim = cosine_similarity(plot_matrix)

    # ---------------------------------------------------------------- helpers
    @property
    def titles(self) -> list[str]:
        return sorted(self.df["title"].tolist())

    def _idx(self, title: str) -> int:
        key = title.strip().lower()
        if key in self._title_index:
            return self._title_index[key]
        matches = [t for t in self._title_index if key in t]
        if len(matches) == 1:
            return self._title_index[matches[0]]
        if not matches:
            raise KeyError(f"Movie not found: '{title}'")
        names = ", ".join(self.df.loc[self._title_index[m], "title"] for m in matches[:5])
        raise KeyError(f"'{title}' is ambiguous. Did you mean: {names}?")

    def search(self, query: str, limit: int = 10) -> list[str]:
        q = query.lower()
        return [t for t in self.titles if q in t.lower()][:limit]

    # ------------------------------------------------------------- recommend
    def recommend(
        self,
        selected_titles: list[str],
        top_n: int = 5,
        genres: list[str] | None = None,
        genre_weight: float | None = None,
    ) -> pd.DataFrame:
        """Recommend movies similar to one or more selected movies.

        selected_titles : movies the user likes (1 or more)
        genres          : optional genre filter - result must contain ALL of these genres
        genre_weight    : override the default weight of genre vs. plot similarity
        """
        if not selected_titles:
            raise ValueError("Select at least one movie.")
        w = self.genre_weight if genre_weight is None else genre_weight
        idxs = [self._idx(t) for t in selected_titles]

        combined = w * self.genre_sim + (1 - w) * self.plot_sim
        score = combined[idxs].mean(axis=0)  # average similarity to all selected movies

        result = self.df.copy()
        result["score"] = score
        result["genre_score"] = self.genre_sim[idxs].mean(axis=0)
        result["plot_score"] = self.plot_sim[idxs].mean(axis=0)
        result = result.drop(index=idxs)  # never recommend what was selected

        if genres:
            wanted = set(genres)
            result = result[result["genre_list"].apply(lambda g: wanted.issubset(g))]

        result = result.sort_values("score", ascending=False).head(top_n)
        return result[["title", "year", "genres", "score", "genre_score", "plot_score"]].reset_index(
            drop=True
        )

    def recommend_by_genre(self, genres: list[str], top_n: int = 10) -> pd.DataFrame:
        """Pure genre browsing: movies matching all genres, ranked by genre overlap then year."""
        wanted = set(genres)
        mask = self.df["genre_list"].apply(lambda g: wanted.issubset(g))
        out = self.df[mask].copy()
        out["n_genres"] = out["genre_list"].apply(len)
        out = out.sort_values(["n_genres", "year"], ascending=[True, False]).head(top_n)
        return out[["title", "year", "genres"]].reset_index(drop=True)

    # ------------------------------------------------------------ evaluation
    def evaluate(self, k: int = 5) -> dict:
        """Simple offline check: for each movie, what share of its top-k recommendations
        share at least one genre with it (genre precision@k)? Useful for the report."""
        hits, total = 0, 0
        for i, title in enumerate(self.df["title"]):
            recs = self.recommend([title], top_n=k)
            base = set(self.df.loc[i, "genre_list"])
            for g in recs["genres"]:
                total += 1
                hits += bool(base & set(g.split("|")))
        return {"k": k, "genre_precision_at_k": round(hits / total, 3), "movies_tested": len(self.df)}
