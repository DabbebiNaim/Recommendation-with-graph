import torch
from neo4j import GraphDatabase
import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
import os

# --- CONFIG ---
# If running in Docker, use the service name 'neo4j'. If local, use 'localhost'.
NEO4J_HOST = os.getenv("NEO4J_HOST", "localhost")
URI = f"bolt://{NEO4J_HOST}:7687"
AUTH = ("neo4j", os.getenv("NEO4J_PASSWORD", "password"))

class GNNDataBuilder:
    def __init__(self, uri, auth):
        self.driver = GraphDatabase.driver(uri, auth=auth)

    def close(self):
        self.driver.close()

    def fetch_data(self):
        print("📥 Fetching data from Neo4j...")
        with self.driver.session() as session:
            # 1. Fetch Movies and Genres
            query_movies = """
            MATCH (m:Movie) 
            RETURN m.movieId as movieId, m.title as title, m.year as year, 
                   [(m)-[:IN_GENRE]->(g) | g.name] as genres
            """
            movies_df = pd.DataFrame([r.data() for r in session.run(query_movies)])

            # 2. Fetch Users
            query_users = "MATCH (u:User) RETURN u.userId as userId"
            users_df = pd.DataFrame([r.data() for r in session.run(query_users)])

            # 3. Fetch Ratings (The Edges)
            query_ratings = """
            MATCH (u:User)-[r:RATED]->(m:Movie)
            RETURN u.userId as userId, m.movieId as movieId, r.rating as rating
            """
            ratings_df = pd.DataFrame([r.data() for r in session.run(query_ratings)])

        return movies_df, users_df, ratings_df

    def process_and_save(self):
        movies, users, ratings = self.fetch_data()
        print(f"   -> Found {len(movies)} movies, {len(users)} users, {len(ratings)} ratings.")

        # --- 1. MAPPING IDS to 0..N ---
        # PyTorch needs contiguous indices (0, 1, 2...)
        
        # Create mappings: Real ID -> Index
        user_id_map = {id: i for i, id in enumerate(users['userId'].unique())}
        movie_id_map = {id: i for i, id in enumerate(movies['movieId'].unique())}
        
        # Map the Ratings DataFrame
        ratings['user_idx'] = ratings['userId'].map(user_id_map)
        ratings['movie_idx'] = ratings['movieId'].map(movie_id_map)

        # --- 2. FEATURE ENGINEERING (One-Hot Genres) ---
        print("⚙️ Encoding Genres...")
        mlb = MultiLabelBinarizer()
        # movies['genres'] is a list of strings. mlb turns it into a binary matrix
        genre_matrix = mlb.fit_transform(movies['genres'])
        movie_features = torch.tensor(genre_matrix, dtype=torch.float)
        
        print(f"   -> Movie Feature Matrix Shape: {movie_features.shape} (Movies x Genres)")

        # --- 3. BUILD EDGE INDEX ---
        # PyTorch Geometric expects shape [2, num_edges]
        # Row 0: Source Nodes (Users)
        # Row 1: Target Nodes (Movies)
        src = torch.tensor(ratings['user_idx'].values, dtype=torch.long)
        dst = torch.tensor(ratings['movie_idx'].values, dtype=torch.long)
        edge_index = torch.stack([src, dst], dim=0)
        edge_attr = torch.tensor(ratings['rating'].values, dtype=torch.float)

        # --- 4. SAVE EVERYTHING ---
        data_payload = {
            'num_users': len(users),
            'num_movies': len(movies),
            'movie_features': movie_features,  # Content features
            'edge_index': edge_index,          # Graph structure
            'edge_label': edge_attr,           # Ratings (Targets)
            'user_map': user_id_map,           # To map back later
            'movie_map': movie_id_map,         # To map back later
            'movie_titles': dict(zip(movies['movieId'], movies['title'])) # Helper for display
        }
        
        torch.save(data_payload, SAVE_PATH)
        print(f"✅ Data saved to {SAVE_PATH}")

if __name__ == "__main__":
    builder = GNNDataBuilder(URI, AUTH)
    try:
        builder.process_and_save()
    except Exception as e:
        print(f"Error: {e}")
    finally:
        builder.close()