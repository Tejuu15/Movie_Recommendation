# 🎬 Movie Recommendation System

A powerful movie recommendation system built with **Streamlit**, **Scikit-Learn**, and **Collaborative Filtering** that suggests movies based on your preferences using multiple recommendation algorithms.

---

## 📋 Features

### Three Recommendation Methods:

1. **🎭 Content-Based Filtering**
   - Analyzes movie genres and characteristics
   - Recommends movies similar to the one you specify
   - Perfect for discovering movies in your favorite genres

2. **👥 Collaborative Filtering**
   - Uses SVD (Singular Value Decomposition) algorithm
   - Analyzes patterns from all users' ratings
   - Recommends movies similar users have enjoyed
   - Provides highly personalized recommendations

3. **🔄 Hybrid Recommendation**
   - Combines both content-based and collaborative filtering
   - Leverages strengths of both approaches
   - Provides more diverse and accurate recommendations

---

## 📁 Project Structure

```
movie-recommendation-system/
│
├── app.py                    # Main Streamlit application
├── movie_recommendation.ipynb # Jupyter notebook with model training
├── svd_model.pkl            # Pre-trained SVD collaborative filtering model
├── cosine_sim.pkl           # Cosine similarity matrix (if needed)
├── movie_indices.pkl        # Movie indices mapping (if needed)
├── movies_cleaned.csv       # Cleaned movie dataset
├── movies_final.csv         # Final processed movies data
├── ratings_cleaned.csv      # Cleaned user ratings dataset
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

---

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.8+ installed on your system
- pip (Python package manager)

### Step 1: Install Dependencies

```bash
# Navigate to your project directory
cd "c:\Users\tejam\Documents\Projects on 6th\ML Pro\Movie recommendation"

# Install all required packages
pip install -r requirements.txt
```

**What gets installed:**

- **Streamlit**: Web framework for interactive ML applications
- **Pandas**: Data manipulation and CSV handling
- **NumPy**: Numerical computing
- **Scikit-Learn**: Machine learning algorithms (TF-IDF, cosine similarity)
- **Joblib**: Model serialization and loading

### Step 2: Verify Data Files

Ensure all required data files are in the project directory:

- ✅ `svd_model.pkl` (trained SVD model)
- ✅ `movies_cleaned.csv` (movie dataset with genres)
- ✅ `ratings_cleaned.csv` (user ratings data)

---

## 🚀 Running the Application

### Launch the Streamlit App

```bash
# From the project directory
streamlit run app.py
```

This will:

1. Start a local web server (typically at `http://localhost:8501`)
2. Open the app in your default browser
3. Load all models and data (first run may take a few seconds)

### Interactive Use

1. **Select Recommendation Type** (sidebar):
   - Content-Based 🎭
   - Collaborative 👥
   - Hybrid 🔄

2. **Configure Settings** (sidebar):
   - Adjust number of recommendations (1-10)

3. **Enter Search Parameters**:
   - **Movie Name**: Enter a movie you like
   - **User ID**: Your unique identifier for personalized recommendations

4. **Click "Get Recommendations"** to view results

---

## 📊 How Each Recommendation Method Works

### Content-Based Filtering 🎭

```
Input: Movie name (e.g., "The Matrix")
       ↓
Analysis: Extract genres and characteristics
       ↓
Calculation: Use TF-IDF vectorizer + Cosine Similarity
       ↓
Output: Movies with similar genres/characteristics
```

**Best for:**

- Discovering similar movies in your favorite genre
- Finding alternatives when you know what you like
- Consistent, genre-based recommendations

---

### Collaborative Filtering 👥

```
Input: User ID (e.g., 1, 42, 150)
       ↓
Analysis: SVD decomposes user-movie rating matrix
       ↓
Prediction: Predict ratings for unwatched movies
       ↓
Output: Top-rated predicted movies for this user
```

**Best for:**

- Personalized recommendations based on your rating history
- Discovering movies similar users enjoyed
- Highly accurate predictions when sufficient rating data exists

---

### Hybrid Recommendation 🔄

```
Input: Movie name + User ID
       ↓
Step 1: Get content-based recommendations
Step 2: Get collaborative recommendations
       ↓
Merge: Combine both recommendation lists
       ↓
Score: Prioritize movies recommended by both methods
       ↓
Output: Top recommendations blending both approaches
```

**Best for:**

- Most accurate and diverse recommendations
- Overcoming cold-start problems
- Maximizing recommendation quality

---

## 🛠️ Technical Details

### Models Used

**SVD (Singular Value Decomposition)**

- Matrix factorization technique
- Decomposes user-movie rating matrix into latent factors
- Trained on the MovieLens dataset
- Handles sparse rating data efficiently

**TF-IDF + Cosine Similarity**

- Text processing for movie genres
- Computes similarity between movie characteristics
- Fast content-based recommendation generation

### Data Pipeline

1. **Data Loading** (Cached):

   ```python
   - Movies dataset: movie IDs, titles, genres, year
   - Ratings dataset: user IDs, movie IDs, ratings, timestamps
   ```

2. **Data Processing**:
   - Missing value handling
   - Genre text vectorization
   - SVD model loading

3. **Recommendation Generation**:
   - User query processing
   - Algorithm application
   - Result ranking and filtering

---

## 📈 Dataset Information

**MovieLens Small Dataset:**

- **Total Movies**: ~9,000
- **Total Users**: ~600
- **Total Ratings**: ~100,000
- **Rating Scale**: 0.5 - 5.0

---

## 🐛 Troubleshooting

### "Movie not found in database"

- Check spelling of movie name
- Try partial movie name
- Look at sidebar statistics for available movies

### "User ID not found"

- Ensure User ID is between 1-600 (for ml-latest-small)
- Check the dataset statistics in the app

### "FileNotFoundError: [Errno 2]"

- Ensure all `.pkl` and `.csv` files are in the project directory
- Check file paths in `app.py`

### Slow Performance on First Run

- Streamlit caches data automatically
- First run loads and processes all data
- Subsequent runs are much faster

---

## 🔧 Customization

### Modify Number of Recommendations

Edit in `app.py` (line ~290):

```python
n_recommendations = st.slider(
    "Number of recommendations:",
    min_value=1,
    max_value=20,  # Change max value here
    value=5,
)
```

### Adjust SVD Model Parameters

Retrain in `movie_recommendation.ipynb`:

```python
svd_model = SVD(
    n_epochs=20,    # More epochs = better but slower
    lr_all=0.005,   # Learning rate
    reg_all=0.02    # Regularization
)
```

### Change Hybrid Weighting

In `hybrid_recommendations()` function, adjust weights:

```python
hybrid_movies = (
    list(common_movies) +      # High priority (both methods)
    list(content_only) +       # Medium priority
    list(collab_only)          # Lower priority
)
```

---

## 📚 Dependencies Explained

| Package        | Purpose                               |
| -------------- | ------------------------------------- |
| `streamlit`    | Web app framework for ML applications |
| `pandas`       | Data manipulation (CSV, DataFrames)   |
| `numpy`        | Numerical computing                   |
| `scikit-learn` | ML algorithms (TF-IDF, similarity)    |
| `joblib`       | Save/load trained models              |

---

## 🎯 Future Enhancements

- [ ] Add movie ratings visualization (★★★★★)
- [ ] Implement feedback loop to improve recommendations
- [ ] Add movie synopsis display
- [ ] Create user profile management
- [ ] Add recommendation confidence scores
- [ ] Integrate with IMDb/TMDB API for movie details
- [ ] Implement deep learning models (neural collaborative filtering)

---

## 📝 Training the Models

To retrain models with new data, use the Jupyter notebook:

```bash
jupyter notebook movie_recommendation.ipynb
```

**Note:** Requires Python 3.9 or 3.10 for `scikit-surprise` library compatibility.

---

## 📄 License

This project uses the MovieLens dataset provided by GroupLens Research.

---

## 👨‍💻 Author

Built with ❤️ using Streamlit, Scikit-Learn, and collaborative filtering.

---

## 📞 Support

For issues or questions:

1. Check the Troubleshooting section
2. Verify all data files are present
3. Ensure Python packages are properly installed
4. Run `pip install -r requirements.txt` again if needed

---

**Happy movie watching! 🎬🍿**
#   M o v i e _ R e c o m m e n d a t i o n  
 #   M o v i e _ R e c o m m e n d a t i o n  
 