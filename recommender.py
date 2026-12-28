import pandas as pd
import numpy as np
import ast
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
def load_movies(path="movies.csv"):
    df = pd.read_csv(path)

    # Extract first genre
    df["genre"] = df["genres"].apply(
        lambda x: ast.literal_eval(x)[0]["name"]
        if pd.notnull(x) and len(ast.literal_eval(x)) > 0
        else "Unknown"
    )

    # Rating
    df["rating"] = df["vote_average"]

    # Year
    df["year"] = pd.to_datetime(df["release_date"]).dt.year

    # Family friendly
    family_genres = ["Animation", "Family"]
    df["family_friendly"] = df["genre"].apply(
        lambda g: 1 if g in family_genres else 0
    )

    # Remove missing values
    df = df.dropna(subset=["runtime", "rating", "year"])

    # Convert to numeric
    df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    # Final cleanup
    df = df.dropna(subset=["runtime", "rating", "year"])

    return df            
# ─────────────────────────────────────────────
# 2. BUILD FEATURE MATRIX (for cosine similarity)
# ─────────────────────────────────────────────
def build_feature_matrix(df):
    le = LabelEncoder()
    df = df.copy()
    df["genre_encoded"] = le.fit_transform(df["genre"])

    scaler = MinMaxScaler()
    features = scaler.fit_transform(df[["genre_encoded", "rating", "runtime", "popularity", "year"]])
    return features, le


# ─────────────────────────────────────────────
# 3. METHOD 1: CONTENT-BASED (Cosine Similarity)
# ─────────────────────────────────────────────
def recommend_cosine(liked_titles, df, features, top_n=5):
    """
    Find movies similar to what the user liked using cosine similarity.
    """
    liked_indices = df[df["title"].isin(liked_titles)].index.tolist()

    if not liked_indices:
        print("  [!] None of your liked movies found in database.")
        return pd.DataFrame()

    # Average feature vector of liked movies
    user_profile = features[liked_indices].mean(axis=0).reshape(1, -1)

    # Compute similarity with all movies
    sim_scores = cosine_similarity(user_profile, features)[0]

    # Exclude already-liked movies
    sim_scores[liked_indices] = -1

    top_indices = sim_scores.argsort()[::-1][:top_n]
    results = df.iloc[top_indices].copy()
    results["similarity_score"] = sim_scores[top_indices].round(3)
    return results


# ─────────────────────────────────────────────
# 4. METHOD 2: RULE-BASED (Genre + Filters)
# ─────────────────────────────────────────────
def recommend_rule_based(preferred_genres, df, min_rating=6.0,
                          family_only=False, max_runtime=None, top_n=5):
    """
    Simple rule-based filter: match genre + apply user constraints.
    """
    filtered = df[df["genre"].isin(preferred_genres)].copy()

    if family_only:
        filtered = filtered[filtered["family_friendly"] == 1]

    if max_runtime:
        filtered = filtered[filtered["runtime"] <= max_runtime]

    filtered = filtered[filtered["rating"] >= min_rating]
    filtered = filtered.sort_values("rating", ascending=False)

    return filtered.head(top_n)


# ─────────────────────────────────────────────
# 5. NEURAL NETWORK: Predict If User Will Like a Movie
# ─────────────────────────────────────────────
def train_neural_network(df):
    """
    Train a small MLP to predict if a user will like a movie.
    We simulate 'like' labels based on rating >= 7.5 (simple heuristic).
    """
    le = LabelEncoder()
    df = df.copy()
    df["genre_encoded"] = le.fit_transform(df["genre"])

    X = df[["genre_encoded", "rating", "runtime", "popularity", "year"]].values
    y = (df["rating"] >= 7.5).astype(int).values  # 1 = likely to like

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Small neural network
    model = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=500, random_state=42)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"\n  [Neural Network] Trained! Test Accuracy: {acc:.0%}")

    return model, scaler, le


def predict_preference(movie_titles, df, model, scaler, le):
    """
    Use neural network to predict preference score for given movies.
    """
    subset = df[df["title"].isin(movie_titles)].copy()
    if subset.empty:
        return subset

    subset["genre_encoded"] = le.transform(subset["genre"])
    X = subset[["genre_encoded", "rating", "runtime", "popularity", "year"]].values
    X_scaled = scaler.transform(X)

    probs = model.predict_proba(X_scaled)[:, 1]
    subset["predicted_like_score"] = probs.round(3)
    return subset.sort_values("predicted_like_score", ascending=False)


# ─────────────────────────────────────────────
# 6. WATCH PLAN BUILDER
# ─────────────────────────────────────────────
def build_watch_plan(recommendations, sessions_per_week=3):
    """
    Spread recommended movies across a week into a simple watch plan.
    """
    days = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    plan = {}
    movie_list = recommendations["title"].tolist()

    chosen_days = days[:sessions_per_week]
    for i, movie in enumerate(movie_list[:sessions_per_week]):
        runtime = recommendations.iloc[i]["runtime"]
        plan[chosen_days[i]] = {"movie": movie, "runtime_min": int(runtime)}

    return plan


# ─────────────────────────────────────────────
# 7. MAIN CLI
# ─────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  🎬  CET251 Movie Recommender & Viewing Planner")
    print("=" * 55)

    df = load_movies()
    features, le_feat = build_feature_matrix(df)

    print(f"\n  Loaded {len(df)} movies across {df['genre'].nunique()} genres.")
    print(f"  Genres: {', '.join(sorted(df['genre'].unique()))}")

    # ── Train Neural Network ──
    nn_model, nn_scaler, nn_le = train_neural_network(df)

    # ── User Input ──
    print("\n" + "-" * 55)
    print("  STEP 1: Tell us movies you've liked")
    print("  (Type titles separated by commas, or press Enter to skip)")
    print("-" * 55)
    print("\n  Sample movies in database:")
    print(" ", ", ".join(df["title"].sample(6, random_state=1).tolist()))

    liked_input = input("\n  Your liked movies: ").strip()
    liked_titles = [t.strip() for t in liked_input.split(",")] if liked_input else []

    print("\n" + "-" * 55)
    print("  STEP 2: Your preferred genres")
    print(f"  Options: {', '.join(sorted(df['genre'].unique()))}")
    print("-" * 55)
    genre_input = input("\n  Your genres (comma-separated): ").strip()
    preferred_genres = [g.strip() for g in genre_input.split(",")] if genre_input else df["genre"].unique().tolist()

    print("\n" + "-" * 55)
    print("  STEP 3: Preferences (press Enter to skip each)")
    print("-" * 55)
    family_input = input("\n  Family-friendly only? (yes/no): ").strip().lower()
    family_only = family_input == "yes"

    runtime_input = input("  Max movie runtime in minutes (e.g. 120): ").strip()
    max_runtime = int(runtime_input) if runtime_input.isdigit() else None

    sessions_input = input("  How many movies per week? (1-5): ").strip()
    sessions = int(sessions_input) if sessions_input.isdigit() else 3

    # ── Run Recommendations ──
    print("\n" + "=" * 55)
    print("  📊  RESULTS")
    print("=" * 55)

    # Method 1: Cosine Similarity
    print("\n  ── METHOD 1: Content-Based (Cosine Similarity) ──")
    if liked_titles:
        cosine_recs = recommend_cosine(liked_titles, df, features, top_n=5)
        if not cosine_recs.empty:
            for _, row in cosine_recs.iterrows():
                print(f"  🎥 {row['title']:<35} | {row['genre']:<12} | ⭐ {row['rating']} | Score: {row['similarity_score']}")
        else:
            print("  No cosine recommendations found.")
    else:
        cosine_recs = pd.DataFrame()
        print("  (Skipped — no liked movies provided)")

    # Method 2: Rule-Based
    print("\n  ── METHOD 2: Rule-Based (Genre + Filters) ──")
    rule_recs = recommend_rule_based(
        preferred_genres, df,
        family_only=family_only,
        max_runtime=max_runtime,
        top_n=5
    )
    if not rule_recs.empty:
        for _, row in rule_recs.iterrows():
            print(f"  🎥 {row['title']:<35} | {row['genre']:<12} | ⭐ {row['rating']} | {row['runtime']} min")
    else:
        print("  No rule-based matches found with your filters.")

    # Neural Network Prediction on rule-based results
    if not rule_recs.empty:
        print("\n  ── NEURAL NETWORK: Preference Prediction ──")
        nn_results = predict_preference(rule_recs["title"].tolist(), df, nn_model, nn_scaler, nn_le)
        for _, row in nn_results.iterrows():
            bar = "█" * int(row["predicted_like_score"] * 10) + "░" * (10 - int(row["predicted_like_score"] * 10))
        for _, row in nn_results.iterrows():
            bar_len = int(row['predicted_like_score'] * 10)
            bar = "█" * bar_len + "░" * (10 - bar_len)
            print(f"  {row['title']:<35} [{bar}] {row['predicted_like_score']:.0%}")

    # Watch Plan
    final_recs = rule_recs if not rule_recs.empty else cosine_recs
    if not final_recs.empty:
        print("\n  ── YOUR WEEKLY WATCH PLAN ──")
        plan = build_watch_plan(final_recs, sessions_per_week=sessions)
        for day, info in plan.items():
            print(f"  📅 {day:<12} → {info['movie']} ({info['runtime_min']} min)")

    print("\n" + "=" * 55)
    print("  ✅  Done! Enjoy your movies 🍿")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
