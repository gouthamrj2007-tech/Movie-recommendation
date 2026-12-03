"""Streamlit web app:  streamlit run app.py"""
import streamlit as st

from recommender import MovieRecommender

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="wide")


@st.cache_resource
def load_model() -> MovieRecommender:
    return MovieRecommender()


rec = load_model()

st.title("🎬 Movie Recommendation System")
st.caption("Recommends movies based on genre and similarity between selected movies.")

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Mode", ["Similar to my movies", "Browse by genre"])
    top_n = st.slider("Number of recommendations", 3, 15, 5)
    if mode == "Similar to my movies":
        weight = st.slider("Genre weight vs. plot weight", 0.0, 1.0, 0.6, 0.05,
                           help="1.0 = only genres matter, 0.0 = only plot description matters")
    st.markdown("---")
    st.write(f"Catalog size: **{len(rec.df)}** movies · **{len(rec.all_genres)}** genres")

genres = st.multiselect("Filter by genre (movie must have all selected genres)", rec.all_genres)

if mode == "Similar to my movies":
    picked = st.multiselect("Select one or more movies you like", rec.titles,
                            default=["Inception"])
    if st.button("Recommend", type="primary", disabled=not picked):
        out = rec.recommend(picked, top_n=top_n, genres=genres or None, genre_weight=weight)
        if out.empty:
            st.warning("No movies match those filters. Try removing a genre.")
        else:
            st.subheader("Recommended for you")
            for _, r in out.iterrows():
                with st.container(border=True):
                    c1, c2 = st.columns([4, 1])
                    c1.markdown(f"**{r.title}** ({r.year})")
                    c1.write(" · ".join(r.genres.split("|")))
                    c2.metric("Match", f"{r.score:.0%}")
            with st.expander("Show score breakdown"):
                st.dataframe(out.round(3), use_container_width=True, hide_index=True)
else:
    if not genres:
        st.info("Pick at least one genre above.")
    else:
        st.dataframe(rec.recommend_by_genre(genres, top_n=top_n),
                     use_container_width=True, hide_index=True)
