import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
import torch.optim as optim
import numpy as np

# --- CONFIG ---
DATA_PATH = "data/gnn_data.pt"
MODEL_PATH = "data/gnn_model.pth"
HIDDEN_CHANNELS = 64
EPOCHS = 101
LEARNING_RATE = 0.01

# --- 1. THE MODEL ARCHITECTURE ---
class RecommenderGNN(torch.nn.Module):
    def __init__(self, num_users, num_movies, num_features):
        super().__init__()
        
        # Embeddings for Users (they have no features, so we learn them from scratch)
        self.user_embedding = nn.Embedding(num_users, HIDDEN_CHANNELS)
        
        # Linear layer to transform Movie Genre features into same dimension
        self.movie_lin = nn.Linear(num_features, HIDDEN_CHANNELS)
        
        # GNN Layers (GraphSAGE)
        # We use 2 layers to aggregate info from "Neighbors of Neighbors"
        self.conv1 = SAGEConv(HIDDEN_CHANNELS, HIDDEN_CHANNELS)
        self.conv2 = SAGEConv(HIDDEN_CHANNELS, HIDDEN_CHANNELS)

    def forward(self, user_indices, movie_indices, movie_features, edge_index):
        # 1. Prepare Initial Node Embeddings
        # Get user embeddings
        user_emb = self.user_embedding.weight 
        
        # Get movie embeddings (Projection of Genre features)
        movie_emb = self.movie_lin(movie_features) 
        
        # Stack them into a single node matrix [Total_Nodes, Hidden_Dim]
        # Order: [Users ... , Movies ...]
        x = torch.cat([user_emb, movie_emb], dim=0)
        
        # 2. Message Passing (The GNN Magic)
        # We need to adjust edge_index because movies start after users in the stacked matrix
        num_users = self.user_embedding.num_embeddings
        
        # Offset movie indices in the edge list so they point to the bottom half of 'x'
        edge_index_shifted = edge_index.clone()
        edge_index_shifted[1] += num_users 
        
        # If the graph is undirected for message passing, we add reverse edges
        # (User->Movie) AND (Movie->User)
        edge_index_sym = torch.cat([edge_index_shifted, edge_index_shifted.flip(0)], dim=1)
        
        # Pass through GNN layers
        x = self.conv1(x, edge_index_sym)
        x = F.relu(x)
        x = F.dropout(x, p=0.2, training=self.training)
        
        x = self.conv2(x, edge_index_sym)
        
        # 3. Extract Final Embeddings for specific Users/Movies requested
        batch_user_emb = x[user_indices]
        batch_movie_emb = x[movie_indices + num_users] # Remember to offset movie index
        
        # 4. Predict Rating (Dot Product)
        # We multiply User vector * Movie vector to get a score
        prediction = (batch_user_emb * batch_movie_emb).sum(dim=1)
        
        return prediction

# --- 2. TRAINING LOOP ---
def train():
    print("🚀 Loading Data...")
    data = torch.load(DATA_PATH)
    
    num_users = data['num_users']
    num_movies = data['num_movies']
    num_features = data['movie_features'].shape[1]
    
    # Tensors
    edge_index = data['edge_index']
    ratings = data['edge_label']
    movie_features = data['movie_features']

    print(f"   - Users: {num_users}, Movies: {num_movies}")
    print("   - Initializing GNN Model...")
    
    model = RecommenderGNN(num_users, num_movies, num_features)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss() # Mean Squared Error for regression

    print("🏃 Starting Training...")
    model.train()
    
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        
        # Forward pass (Predict ratings for all existing edges)
        # In a real huge graph, we would use a DataLoader/Mini-batching. 
        # For 100k edges, full batch is fine on most laptops.
        
        # Get source (users) and target (movies) from edge_index
        user_indices = edge_index[0]
        movie_indices = edge_index[1]
        
        predictions = model(user_indices, movie_indices, movie_features, edge_index)
        
        # Calculate Loss (Difference between Prediction and Real Rating)
        loss = criterion(predictions, ratings)
        
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0:
            print(f"   Epoch {epoch:03d} | Loss (MSE): {loss.item():.4f}")

    # Save Model
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"✅ Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()