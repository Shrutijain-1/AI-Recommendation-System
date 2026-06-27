
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("raw_skills.csv")

# User input
user_input = input("Enter your skills: ")

# Prepare data
skills = df["Skills"].tolist()
all_text = skills + [user_input]

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(all_text)

# Cosine Similarity
user_vector = tfidf_matrix[-1]
job_vectors = tfidf_matrix[:-1]

similarity = cosine_similarity(user_vector, job_vectors)

# Add scores
df["Score"] = similarity.flatten()

# Sort recommendations
result = df.sort_values(by="Score", ascending=False)

# Display Top 3
print("\nTop 3 Recommendations:\n")

for index, row in result.head(3).iterrows():
    print(f"{row['Role']} : {row['Score']:.2f}")