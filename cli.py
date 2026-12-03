"""Command-line interface for the Movie Recommendation System."""
import argparse

from recommender import MovieRecommender


def main() -> None:
    p = argparse.ArgumentParser(description="Movie Recommendation System")
    p.add_argument("-m", "--movies", nargs="+", help='Selected movie titles, e.g. -m "Inception" "The Matrix"')
    p.add_argument("-g", "--genres", nargs="+", help="Genre filter, e.g. -g Sci-Fi Thriller")
    p.add_argument("-n", "--top", type=int, default=5, help="Number of recommendations")
    p.add_argument("-w", "--genre-weight", type=float, default=0.6, help="Genre vs plot weight (0-1)")
    p.add_argument("--list-genres", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    a = p.parse_args()

    rec = MovieRecommender(genre_weight=a.genre_weight)

    if a.list_genres:
        print(", ".join(rec.all_genres)); return
    if a.evaluate:
        print(rec.evaluate()); return
    if a.movies:
        out = rec.recommend(a.movies, top_n=a.top, genres=a.genres)
    elif a.genres:
        out = rec.recommend_by_genre(a.genres, top_n=a.top)
    else:
        p.error("Provide --movies and/or --genres")

    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
