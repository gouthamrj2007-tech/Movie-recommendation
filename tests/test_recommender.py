import pytest

from recommender import MovieRecommender


@pytest.fixture(scope="module")
def rec():
    return MovieRecommender()


def test_does_not_recommend_selected_movie(rec):
    out = rec.recommend(["Inception"], top_n=10)
    assert "Inception" not in out["title"].values


def test_returns_requested_count(rec):
    assert len(rec.recommend(["The Matrix"], top_n=7)) == 7


def test_sorted_by_score(rec):
    s = rec.recommend(["Toy Story"], top_n=8)["score"].tolist()
    assert s == sorted(s, reverse=True)


def test_genre_filter(rec):
    out = rec.recommend(["Toy Story"], top_n=5, genres=["Family"])
    assert all("Family" in g for g in out["genres"])


def test_multiple_movies(rec):
    out = rec.recommend(["Inception", "The Matrix"], top_n=5)
    assert len(out) == 5


def test_partial_title_and_case(rec):
    assert len(rec.recommend(["inception"], top_n=3)) == 3


def test_unknown_movie(rec):
    with pytest.raises(KeyError):
        rec.recommend(["Not A Real Movie"])


def test_empty_selection(rec):
    with pytest.raises(ValueError):
        rec.recommend([])


def test_genre_only(rec):
    out = rec.recommend_by_genre(["Horror"], top_n=5)
    assert all("Horror" in g for g in out["genres"])
