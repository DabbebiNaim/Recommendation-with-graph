# 🎬 Graph-Based Movie Recommendation System

A full-stack AI recommendation engine combining **Knowledge Graphs (Neo4j)**, **Collaborative Filtering (Graph Data Science)**, and **Deep Learning (GraphSAGE/PyTorch)**.

![Python](https://img.shields.io/badge/Python-3.9-blue)
![Neo4j](https://img.shields.io/badge/Neo4j-5.12-green)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100-teal)
![Docker](https://img.shields.io/badge/Docker-Compose-blue)

## 🏗 Architecture
This project demonstrates a hybrid recommendation approach:
1.  **Content-Based Filtering:** Uses Cypher queries to find movies with similar genres (Jaccard Similarity).
2.  **Collaborative Filtering:** Uses **Neo4j Graph Data Science (GDS)** to generate node embeddings (FastRP) and find neighbors (KNN).
3.  **Deep Learning (GNN):** Uses **PyTorch Geometric** to train a GraphSAGE model for link prediction (predicting user ratings).

## 🚀 Quick Start (Docker)

**Prerequisites:** Docker & Docker Compose installed.

1.  **Clone the repo**
    ```bash
    git clone https://github.com/YOUR_USERNAME/graph-recsys.git
    cd graph-recsys
    ```

2.  **Start the Services**
    This spins up Neo4j, the FastAPI Backend, and the Streamlit UI.
    ```bash
    docker-compose up --build
    ```

3.  **Initialize the Data** (Once containers are running)
    Open a new terminal and run:
    ```bash
    # Windows (if using venv locally)
    python src/build_graph.py           # Ingests data into Neo4j
    python src/recs_collaborative.py    # Runs GDS algorithms
    
    # OR run inside the api container
    docker exec -it graph_api python src/build_graph.py
    docker exec -it graph_api python src/recs_collaborative.py
    ```

4.  **Access the App**
    *   **Frontend UI:** http://localhost:8501
    *   **Backend API:** http://localhost:8000/docs
    *   **Neo4j Browser:** http://localhost:7474

## 📂 Project Structure
```text
├── api/                 # FastAPI Backend
├── data/                # MovieLens Dataset
├── src/                 # Logic Scripts
│   ├── build_graph.py         # ETL Pipeline
│   ├── recs_content.py        # Cypher Recommendations
│   ├── recs_collaborative.py  # GDS/KNN Pipeline
│   ├── train_gnn.py           # PyTorch Geometric Training
│   └── gnn_inference.py       # Inference Engine
├── ui/                  # Streamlit Dashboard
├── docker-compose.yml   # Orchestration
└── Dockerfile.api/ui    # Container Definitions