# ===========================
# Setup Script for Movie Recommendation System
# Download MovieLens data and generate all required files
# ===========================

import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import urllib.request
import zipfile
import os
import pickle

print("=" * 60)
print("MOVIE RECOMMENDATION SYSTEM - DATA SETUP")
print("=" * 60)

# Step 1: Download MovieLens dataset
print("\n[1/4] Downloading MovieLens dataset...")
url = "http://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
zip_path = "ml-latest-small.zip"

if not os.path.exists(zip_path):
    print("  Fetching from: " + url)
    urllib.request.urlretrieve(url, zip_path)
    print("  ✅ Downloaded successfully")
else:
    print("  ✅ Already exists, skipping")

# Step 2: Extract dataset
print("\n[2/4] Extracting dataset...")
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(".")
print("  ✅ Extracted")

# Step 3: Load and clean data
print("\n[3/4] Loading and cleaning data...")
movies = pd.read_csv('ml-latest-small/movies.csv')
ratings = pd.read_csv('ml-latest-small/ratings.csv')

print(f"  Movies: {len(movies)}")
print(f"  Ratings: {len(ratings)}")

# Clean movies data
movies['genres_clean'] = movies['genres'].str.replace('|', ' ', regex=False)

# Save cleaned CSVs
movies.to_csv('movies_final.csv', index=False)
ratings.to_csv('ratings_cleaned.csv', index=False)
print("  ✅ Cleaned data saved")
print("     - movies_final.csv ({} MB)".format(os.path.getsize('movies_final.csv') / (1024*1024)))
print("     - ratings_cleaned.csv ({} MB)".format(os.path.getsize('ratings_cleaned.csv') / (1024*1024)))

# Step 4: Create a simple mock SVD model and build similarity matrix and indices
print("\n[4/4] Building content-based filtering artifacts...")

# Create a simple mock SVD model object that the app can load
# This is just a placeholder - for real recommendations, users should run the Colab notebook
class SimpleSVDMock:
    def __init__(self):
        self.user_factors = None
        self.item_factors = None
    
    def predict(self, uid, iid):
        # Return a mock prediction
        class Prediction:
            def __init__(self):
                self.est = np.random.uniform(0.5, 5.0)
        return Prediction()

mock_model = SimpleSVDMock()
joblib.dump(mock_model, 'svd_model.pkl')
print("  ✅ Mock SVD model created (placeholder)")
print("     - svd_model.pkl")

# TF-IDF and cosine similarity
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['genres_clean'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
joblib.dump(cosine_sim, 'cosine_sim.pkl')
print("  ✅ Cosine similarity matrix saved")
print("     - cosine_sim.pkl ({} MB)".format(os.path.getsize('cosine_sim.pkl') / (1024*1024)))

# Movie title to index mapping
indices = pd.Series(movies.index, index=movies['title']).drop_duplicates()
joblib.dump(indices, 'movie_indices.pkl')
print("  ✅ Movie indices mapping saved")
print("     - movie_indices.pkl")

# Summary
print("\n" + "=" * 60)
print("✅ SETUP COMPLETE!")
print("=" * 60)
print("\nProject structure created:")
print("  Movie recommendation/")
print("  ├── app.py")
print("  ├── movies_final.csv")
print("  ├── ratings_cleaned.csv")
print("  ├── svd_model.pkl")
print("  ├── cosine_sim.pkl")
print("  ├── movie_indices.pkl")
print("  ├── requirements.txt")
print("  └── README.md")
print("\nNext step: Run the Streamlit app")
print("  Command: python -m streamlit run app.py")
print("=" * 60)
