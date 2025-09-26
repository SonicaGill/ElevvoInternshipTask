# MovieRecommendationSystem.py
import os
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------
# Load MovieLens dataset (local files)
# ---------------------------------------------------
def load_movielens_100k(path="ml-100k"):
    ratings_file = os.path.join(path, "u.data")
    movies_file = os.path.join(path, "u.item")

    if not os.path.exists(ratings_file) or not os.path.exists(movies_file):
        return None, None

    ratings = pd.read_csv(
        ratings_file,
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
        engine="python"
    )
    movies = pd.read_csv(
        movies_file,
        sep="|",
        encoding="latin-1",
        names=["movie_id", "title"],
        usecols=[0, 1],
        engine="python"
    )
    return ratings, movies


# ---------------------------------------------------
# Synthetic dataset (fallback)
# ---------------------------------------------------
def make_sample_dataset():
    ratings = pd.DataFrame({
        "user_id": [1, 1, 1, 2, 2, 3, 3, 4, 5],
        "movie_id": [1, 2, 3, 2, 3, 1, 4, 2, 5],
        "rating": [5, 4, 3, 5, 4, 2, 4, 3, 5],
        "timestamp": [0] * 9,
    })
    movies = pd.DataFrame({
        "movie_id": [1, 2, 3, 4, 5],
        "title": ["Movie A", "Movie B", "Movie C", "Movie D", "Movie E"]
    })
    return ratings, movies


# ---------------------------------------------------
# Train/Test Split (Leave-One-Out)
# ---------------------------------------------------
def leave_one_out_split(ratings, min_ratings=2, seed=42):
    np.random.seed(seed)
    test_indices = []
    for uid, group in ratings.groupby("user_id"):
        if len(group) >= min_ratings:
            idx = np.random.choice(group.index)
            test_indices.append(idx)
    test = ratings.loc[test_indices]
    train = ratings.drop(test_indices)
    return train, test


# ---------------------------------------------------
# Train User-User CF
# ---------------------------------------------------
def train_user_based(train):
    user_item = train.pivot(index="user_id", columns="movie_id", values="rating").fillna(0)
    user_means = user_item.replace(0, np.nan).mean(axis=1)
    train_centered = user_item.sub(user_means, axis=0).fillna(0)
    sim_matrix = cosine_similarity(train_centered)
    sim_df = pd.DataFrame(sim_matrix, index=user_item.index, columns=user_item.index)
    return user_item, train_centered, user_means, sim_df


# ---------------------------------------------------
# Recommend Movies
# ---------------------------------------------------
def recommend_top_k(user_id, user_item, train_centered, user_means, sim_df, k=10, n_neighbors=20):
    if user_id not in sim_df.index or user_id not in user_item.index:
        return [], pd.Series(dtype=float)

    sims = sim_df.loc[user_id].copy()
    sims.drop(labels=[user_id], inplace=True, errors="ignore")
    neighbors = sims.sort_values(ascending=False).head(n_neighbors)

    denom = np.abs(neighbors.values).sum()
    if denom == 0:
        base = user_means.get(user_id, 0.0)
        preds = pd.Series(base, index=user_item.columns)
    else:
        weighted_arr = neighbors.values @ train_centered.loc[neighbors.index].values
        preds_arr = weighted_arr / denom + user_means.loc[user_id]
        preds = pd.Series(preds_arr, index=train_centered.columns)

    seen_mask = user_item.loc[user_id] > 0
    preds = preds.where(~seen_mask, other=-np.inf)
    top = preds.sort_values(ascending=False).head(k)
    return top.index.tolist(), top


# ---------------------------------------------------
# Precision@K Evaluation
# ---------------------------------------------------
def evaluate_precision_at_k(train, test, movies, k=5):
    user_item, train_centered, user_means, sim_df = train_user_based(train)
    hits, total = 0, 0
    for _, row in test.iterrows():
        uid, mid = row["user_id"], row["movie_id"]
        if uid not in user_item.index:
            continue
        rec_ids, _ = recommend_top_k(uid, user_item, train_centered, user_means, sim_df, k=k)
        if mid in rec_ids:
            hits += 1
        total += 1
    precision = hits / total if total > 0 else 0.0
    return precision, total, hits


# ---------------------------------------------------
# Streamlit App
# ---------------------------------------------------
st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="wide")
st.title("🎬 Movie Recommendation System")
st.markdown(
    "This is a **User-User Collaborative Filtering Recommender** built with the "
    "**MovieLens 100K dataset** or synthetic demo data."
)

# Sidebar
st.sidebar.header("⚙️ Settings")
data_choice = st.sidebar.radio("Select dataset:", ["MovieLens 100K", "Synthetic (demo)"])
k = st.sidebar.slider("K for Precision@K", 1, 20, 5)
topn = st.sidebar.slider("Number of recommendations", 5, 20, 10)

# Load dataset
if data_choice == "MovieLens 100K":
    ratings, movies = load_movielens_100k()
    if ratings is None:
        st.warning("⚠️ MovieLens files not found in 'ml-100k/'. Using synthetic dataset instead.")
        ratings, movies = make_sample_dataset()
else:
    ratings, movies = make_sample_dataset()

ratings["user_id"] = ratings["user_id"].astype(int)
ratings["movie_id"] = ratings["movie_id"].astype(int)

# Train/Test
train, test = leave_one_out_split(ratings, min_ratings=2, seed=42)
user_item, train_centered, user_means, sim_df = train_user_based(train)
movies_indexed = movies.set_index("movie_id")

if user_item.shape[0] == 0 or user_item.shape[1] == 0:
    st.error("Not enough data to build user-item matrix.")
    st.stop()

# Select user
user_list = sorted(user_item.index.tolist())
selected_user = st.selectbox("👤 Select a user:", user_list, index=0)

# Recommendations
rec_ids, rec_series = recommend_top_k(selected_user, user_item, train_centered, user_means, sim_df, k=topn)
titles = movies_indexed.reindex(rec_ids)["title"].fillna("Unknown").tolist()

st.subheader(f"🎯 Top {topn} Recommendations for User {selected_user}")
if len(titles) == 0:
    st.write("No recommendations available for this user.")
else:
    for rank, title in enumerate(titles, start=1):
        st.write(f"**{rank}.** {title}")

# Evaluation
st.subheader("📊 Evaluation")
precision, total, hits = evaluate_precision_at_k(train, test, movies, k=k)
st.metric(label=f"Precision@{k}", value=f"{precision:.3f}")
st.write(f"Total test cases considered: {total}, Hits: {hits}")

# Dataset Preview
with st.expander("🔍 See dataset preview"):
    st.write("### Ratings Data (head)")
    st.dataframe(ratings.head(10))
    st.write("### Movies Data (head)")
    st.dataframe(movies.head(10))
