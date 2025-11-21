import pandas as pd
import os
import re

# Define paths
RAW_PATH = os.path.join("data", "raw")
PROCESSED_PATH = os.path.join("data", "processed")

# Create processed folder if it doesn't exist
os.makedirs(PROCESSED_PATH, exist_ok=True)

def process_movies():
    print("🧹 Processing Movies...")
    # Load movies
    movies = pd.read_csv(os.path.join(RAW_PATH, "movies.csv"))
    
    # Function to extract year from title "Toy Story (1995)" -> 1995
    def extract_year(title):
        match = re.search(r'\((\d{4})\)', title)
        if match:
            return int(match.group(1))
        return None # Return None if no year found

    # Apply extraction
    movies['year'] = movies['title'].apply(extract_year)
    
    # Remove the year from the title to clean it up
    movies['title'] = movies['title'].str.replace(r'\(\d{4}\)', '', regex=True).str.strip()
    
    # Handle missing genres
    movies['genres'] = movies['genres'].replace('(no genres listed)', '')
    
    # Save
    output_file = os.path.join(PROCESSED_PATH, "movies.csv")
    movies.to_csv(output_file, index=False)
    print(f"   -> Saved {len(movies)} movies to {output_file}")

def process_ratings():
    print("🧹 Processing Ratings...")
    # Load ratings
    ratings = pd.read_csv(os.path.join(RAW_PATH, "ratings.csv"))
    
    # We don't need to change much here, just ensure types are safe
    # neo4j likes standard CSVs
    
    output_file = os.path.join(PROCESSED_PATH, "ratings.csv")
    ratings.to_csv(output_file, index=False)
    print(f"   -> Saved {len(ratings)} ratings to {output_file}")

if __name__ == "__main__":
    print("🚀 Starting Data Prep...")
    process_movies()
    process_ratings()
    print("✅ Data Preparation Complete.")