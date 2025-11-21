from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from neo4j import GraphDatabase

# Import our engines
from src.recs_content import ContentEngine
from src.gnn_inference import GNNPredictor
import os
# If running in Docker, use 'neo4j' host. If local, use 'localhost'.
NEO4J_HOST = os.getenv("NEO4J_HOST", "localhost")
URI = f"bolt://{NEO4J_HOST}:7687"
AUTH = ("neo4j", os.getenv("NEO4J_PASSWORD", "password"))

# --- APP INITIALIZATION ---
app = FastAPI(title="Movie RecSys AI", version="1.0")

# Global instances (Singleton pattern)
neo4j_driver = None
content_engine = None
gnn_predictor = None

@app.on_event("startup")
async def startup_event():
    global neo4j_driver, content_engine, gnn_predictor
    print("🚀 Starting up System...")
    
    # Connect to Neo4j
    try:
        content_engine = ContentEngine(URI, AUTH)
        neo4j_driver = content_engine.driver # Reuse driver
        print("   -> Neo4j Connected")
    except Exception as e:
        print(f"   -> Failed to connect to Neo4j: {e}")

    # Load GNN
    try:
        gnn_predictor = GNNPredictor()
        print("   -> GNN Model Loaded")
    except Exception as e:
        print(f"   -> Failed to load GNN: {e}")

@app.on_event("shutdown")
async def shutdown_event():
    if content_engine:
        content_engine.close()
    print("🛑 System Shutdown.")

# --- DATA MODELS ---
class MovieRec(BaseModel):
    title: str
    score: float
    reason: Optional[str] = None

# --- ROUTES ---

@app.get("/")
def read_root():
    return {"message": "Movie Recommendation Graph API is Online 🟢"}

@app.get("/recommend/content/{movie_title}", response_model=List[MovieRec])
def get_content_recommendations(movie_title: str):
    """
    Strategy: Content-Based Filtering (Neo4j)
    Logic: Shared Genres (Jaccard Index)
    """
    results = content_engine.get_similar_movies(movie_title)
    if not results:
        raise HTTPException(status_code=404, detail="Movie not found or no similarities.")
    
    return [
        MovieRec(title=r['title'], score=r['score'], reason="Similar Genres") 
        for r in results
    ]

@app.get("/recommend/collaborative/{movie_title}", response_model=List[MovieRec])
def get_collaborative_recommendations(movie_title: str):
    """
    Strategy: Collaborative Filtering (Neo4j GDS)
    Logic: KNN on FastRP Embeddings (Pre-calculated 'SIMILAR' relationship)
    """
    query = """
    MATCH (m:Movie {title: $title})-[r:SIMILAR]->(other:Movie)
    RETURN other.title as title, r.score as score
    ORDER BY score DESC LIMIT 10
    """
    with neo4j_driver.session() as session:
        result = session.run(query, title=movie_title)
        data = [record.data() for record in result]
    
    if not data:
        raise HTTPException(status_code=404, detail="Movie not found or no GDS links.")

    return [
        MovieRec(title=r['title'], score=r['score'], reason="Similar Users Watched This") 
        for r in data
    ]

@app.get("/recommend/gnn/{user_id}", response_model=List[MovieRec])
def get_gnn_recommendations(user_id: int):
    """
    Strategy: Deep Learning (GraphSAGE)
    Logic: Predict rating for unwatched movies
    """
    if not gnn_predictor:
        raise HTTPException(status_code=500, detail="GNN Model not loaded.")
        
    recs = gnn_predictor.predict_for_user(user_id)
    
    if not recs:
        raise HTTPException(status_code=404, detail="User not found or cold start.")
        
    return [
        MovieRec(title=r['title'], score=r['score'], reason="AI Predicted High Rating") 
        for r in recs
    ]