import torch
import pandas as pd
import os
from src.train_gnn import RecommenderGNN  # Import the architecture class

# Config
DATA_PATH = "data/gnn_data.pt"
MODEL_PATH = "data/gnn_model.pth"

class GNNPredictor:
    def __init__(self):
        self.model = None
        self.data = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._load_artifacts()

    def _load_artifacts(self):
        print("🔌 Loading GNN Model & Data...")
        if not os.path.exists(DATA_PATH) or not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("Model or Data files missing. Run training first.")

        # Load Data (Mappings and Features)
        self.data = torch.load(DATA_PATH, map_location=self.device)
        
        # Initialize Model Architecture
        num_users = self.data['num_users']
        num_movies = self.data['num_movies']
        num_features = self.data['movie_features'].shape[1]
        
        self.model = RecommenderGNN(num_users, num_movies, num_features)
        
        # Load Trained Weights
        self.model.load_state_dict(torch.load(MODEL_PATH, map_location=self.device))
        self.model.to(self.device)
        self.model.eval() # Set to evaluation mode (turns off dropout)
        print("✅ GNN Predictor Ready.")

    def predict_for_user(self, user_id, top_k=10):
        """
        Predicts ratings for ALL movies for a specific user.
        Handles Type Mismatch (Int vs String) automatically.
        """
        # --- FIX START: Handle Data Types ---
        # The map keys might be strings (from Neo4j) or ints. Check both.
        user_idx = None
        
        # Try 1: Direct match
        if user_id in self.data['user_map']:
            user_idx = self.data['user_map'][user_id]
            
        # Try 2: String conversion (Most likely needed)
        elif str(user_id) in self.data['user_map']:
            user_idx = self.data['user_map'][str(user_id)]
            
        # Try 3: Int conversion (If map has ints but input is str)
        else:
            try:
                if int(user_id) in self.data['user_map']:
                    user_idx = self.data['user_map'][int(user_id)]
            except:
                pass

        if user_idx is None:
            print(f"⚠️ User ID {user_id} not found in training data map.")
            return [] # Cold Start problem
        # --- FIX END ---

        # 2. Prepare Inputs for ALL movies
        num_movies = self.data['num_movies']
        
        # Create tensor of [user_idx, user_idx, ...] repeated num_movies times
        user_indices = torch.tensor([user_idx] * num_movies, dtype=torch.long).to(self.device)
        movie_indices = torch.arange(num_movies, dtype=torch.long).to(self.device)
        
        # 3. Run Inference
        with torch.no_grad():
            predictions = self.model(
                user_indices, 
                movie_indices, 
                self.data['movie_features'].to(self.device), 
                self.data['edge_index'].to(self.device)
            )

        # 4. Filter out watched movies
        user_edges = self.data['edge_index'][0] == user_idx
        watched_movie_indices = self.data['edge_index'][1][user_edges]
        
        predictions[watched_movie_indices] = -float('inf')

        # 5. Select Top K
        top_scores, top_indices = torch.topk(predictions, top_k)
        
        results = []
        # Reverse map helper
        idx_to_movie_id = {v: k for k, v in self.data['movie_map'].items()}
        
        for score, idx in zip(top_scores, top_indices):
            idx = idx.item()
            movie_id = idx_to_movie_id.get(idx)
            title = self.data['movie_titles'].get(movie_id, "Unknown")
            results.append({"title": title, "score": float(score), "movieId": movie_id})

        return results

# Small test block
if __name__ == "__main__":
    predictor = GNNPredictor()
    recs = predictor.predict_for_user(1) # Test with User ID 1
    print(recs)