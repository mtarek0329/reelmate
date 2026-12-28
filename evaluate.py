"""
evaluate.py
Compares Method 1 (Cosine Similarity) vs Method 2 (Rule-Based)
and shows neural network accuracy.
Run this to see the AI comparison required by the project.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from recommender import (load_movies, build_feature_matrix,
                         recommend_cosine, recommend_rule_based,
                         train_neural_network, predict_preference)


def evaluate():
    print("=" * 60)
    print("  CET251 - AI Method Comparison & Evaluation")
    print("=" * 60)

    df = load_movies()
    features, _ = build_feature_matrix(df)

    # ── Test Case 1 ──
    print("\n📋 TEST CASE 1: Action fan who liked Dark Knight & John Wick")
    liked = ["The Dark Knight", "John Wick"]
    genres = ["Action", "Thriller"]

    cosine_res = recommend_cosine(liked, df, features, top_n=5)
    rule_res = recommend_rule_based(genres, df, min_rating=7.0, top_n=5)

    print("\n  Cosine Similarity Recommendations:")
    if not cosine_res.empty:
        for _, r in cosine_res.iterrows():
            print(f"    → {r['title']} ({r['genre']}) ⭐{r['rating']} score={r['similarity_score']}")

    print("\n  Rule-Based Recommendations:")
    for _, r in rule_res.iterrows():
        print(f"    → {r['title']} ({r['genre']}) ⭐{r['rating']}")

    overlap = set(cosine_res["title"]) & set(rule_res["title"])
    print(f"\n  Overlap between methods: {len(overlap)} movies → {overlap if overlap else 'none (methods differ!)'}")

    # ── Test Case 2 ──
    print("\n" + "─" * 60)
    print("📋 TEST CASE 2: Family movie night (Animation, short runtime)")
    rule_family = recommend_rule_based(
        ["Animation", "Adventure"], df,
        family_only=True, max_runtime=110, min_rating=6.5, top_n=5
    )
    print("\n  Rule-Based (family filter) Results:")
    for _, r in rule_family.iterrows():
        print(f"    → {r['title']} | {r['runtime']} min | ⭐{r['rating']}")

    # ── Test Case 3 ──
    print("\n" + "─" * 60)
    print("📋 TEST CASE 3: Sci-Fi fan, no liked history (cold start)")
    cold_cosine = recommend_cosine([], df, features, top_n=5)
    cold_rule = recommend_rule_based(["Sci-Fi"], df, min_rating=7.0, top_n=5)
    print("  Cosine: (no liked movies → no recommendations — expected)")
    print("  Rule-Based:")
    for _, r in cold_rule.iterrows():
        print(f"    → {r['title']} ⭐{r['rating']}")

    # ── Neural Network Evaluation ──
    print("\n" + "─" * 60)
    print("🧠 NEURAL NETWORK EVALUATION")

    le = LabelEncoder()
    df2 = df.copy()
    df2["genre_encoded"] = le.fit_transform(df2["genre"])
    X = df2[["genre_encoded", "rating", "runtime", "popularity", "year"]].values
    y = (df2["rating"] >= 7.5).astype(int).values

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    model = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=500, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"\n  Accuracy: {accuracy_score(y_test, y_pred):.0%}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Won't Like", "Will Like"]))

    # ── Summary Table ──
    print("─" * 60)
    print("📊 METHOD COMPARISON SUMMARY")
    print("─" * 60)
    print(f"  {'Method':<30} {'Needs Liked Movies':<22} {'Filters':<10} {'Ranked'}")
    print(f"  {'Cosine Similarity':<30} {'Yes':<22} {'No':<10} {'By similarity score'}")
    print(f"  {'Rule-Based':<30} {'No':<22} {'Yes':<10} {'By rating'}")
    print(f"  {'Neural Network':<30} {'No':<22} {'No':<10} {'By predicted score'}")
    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    evaluate()
