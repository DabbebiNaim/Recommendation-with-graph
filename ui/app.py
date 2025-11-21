import streamlit as st
import requests
import pandas as pd

# --- CONFIG ---
import os

# If running in Docker, access API via its service name 'api' (internal) 
# OR use localhost if accessing from browser (external). 
# Usually, Streamlit runs server-side, so:
API_URL = os.getenv("API_URL", "http://api:8000")

st.set_page_config(page_title="Movie Graph AI", layout="wide")

st.title("🎬 Movie Recommendation Graph AI")
st.markdown("Powered by **Neo4j, Graph Data Science, and Graph Neural Networks**")

# --- SIDEBAR ---
st.sidebar.header("Select Mode")
mode = st.sidebar.radio("Choose Recommendation Type:", 
    ["Movie Similarity (Content & Collaborative)", "Personalized (GNN)"])

# --- FUNCTION TO CALL API ---
def get_recs(endpoint, query):
    try:
        response = requests.get(f"{API_URL}/{endpoint}/{query}")
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error {response.status_code}: {response.json().get('detail', 'Unknown error')}")
            return []
    except requests.exceptions.ConnectionError:
        st.error("🚨 API is down! Make sure uvicorn is running.")
        return []

# --- TAB 1: MOVIE SIMILARITY ---
if mode == "Movie Similarity (Content & Collaborative)":
    st.subheader("Find similar movies")
    movie_title = st.text_input("Enter a Movie Title (exact match):", "Toy Story")
    
    if st.button("Get Recommendations"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.info("📖 Content-Based (Shared Genres)")
            data_content = get_recs("recommend/content", movie_title)
            if data_content:
                df = pd.DataFrame(data_content)
                st.dataframe(df[['title', 'score']], use_container_width=True)

        with col2:
            st.success("🤝 Collaborative (User Behavior / GDS)")
            data_collab = get_recs("recommend/collaborative", movie_title)
            if data_collab:
                df = pd.DataFrame(data_collab)
                st.dataframe(df[['title', 'score']], use_container_width=True)

# --- TAB 2: PERSONALIZED GNN ---
elif mode == "Personalized (GNN)":
    st.subheader("Deep Learning Predictions for Users")
    user_id = st.number_input("Enter User ID (1-610):", min_value=1, max_value=610, value=1)
    
    if st.button("Predict What They Will Like"):
        st.warning("🧠 Graph Neural Network Prediction")
        with st.spinner("Running Neural Network Inference..."):
            data_gnn = get_recs("recommend/gnn", user_id)
        
        if data_gnn:
            df = pd.DataFrame(data_gnn)
            st.dataframe(df, use_container_width=True)
            
            st.markdown("### Why these results?")
            st.write("""
            The GNN analyzed the graph structure. It looked at this user's history 
            and aggregated features from neighboring movies to predict links 
            that don't exist yet.
            """)