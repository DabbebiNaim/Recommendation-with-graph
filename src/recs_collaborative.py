from neo4j import GraphDatabase
import time

import os

# --- CONFIG ---
# If running in Docker, use the service name 'neo4j'. If local, use 'localhost'.
NEO4J_HOST = os.getenv("NEO4J_HOST", "localhost")
URI = f"bolt://{NEO4J_HOST}:7687"
AUTH = ("neo4j", os.getenv("NEO4J_PASSWORD", "password"))

class CollaborativeEngine:
    def __init__(self, uri, auth):
        self.driver = GraphDatabase.driver(uri, auth=auth)

    def close(self):
        self.driver.close()

    def run_gds_pipeline(self):
        print("🚀 Starting GDS Pipeline (Collaborative Filtering)...")
        
        with self.driver.session() as session:
            # 1. Clean up old projections or relationships if they exist
            print("... Cleaning old data")
            session.run("MATCH ()-[r:SIMILAR]->() DELETE r")
            session.run("CALL gds.graph.drop('movie_recs', false)")

            # 2. Create In-Memory Graph Projection
            # We project Users and Movies, and the RATED relationship.
            # orientation: 'UNDIRECTED' helps algorithms see connections both ways.
            print("... Projecting Graph into Memory")
            session.run("""
                CALL gds.graph.project(
                    'movie_recs',
                    ['User', 'Movie'],
                    {
                        RATED: {
                            orientation: 'UNDIRECTED',
                            properties: 'rating'
                        }
                    }
                )
            """)

            # 3. Run FastRP (Fast Random Projection)
            # This creates an 'embedding' property on every node.
            # Ideally, nodes with similar neighbors get similar embeddings.
            print("... Generating Embeddings (FastRP)")
            session.run("""
                CALL gds.fastRP.mutate('movie_recs', {
                    embeddingDimension: 64,
                    randomSeed: 42,
                    mutateProperty: 'embedding'
                })
            """)

            # 4. Run KNN (K-Nearest Neighbors)
            # This finds the top 10 similar movies for every movie and writes a relationship.
            print("... finding Neighbors (KNN) & Writing Relationships")
            session.run("""
                CALL gds.knn.write('movie_recs', {
                    nodeLabels: ['Movie'],
                    nodeProperties: ['embedding'],
                    writeRelationshipType: 'SIMILAR',
                    writeProperty: 'score',
                    topK: 10
                })
            """)

            # 5. Clean up Memory
            session.run("CALL gds.graph.drop('movie_recs', false)")
            print("✅ GDS Pipeline Complete. 'SIMILAR' relationships created.")

    def get_recommendations(self, movie_title):
        query = """
        MATCH (m:Movie {title: $title})-[r:SIMILAR]->(other:Movie)
        RETURN other.title as title, r.score as score
        ORDER BY score DESC
        LIMIT 10
        """
        with self.driver.session() as session:
            result = session.run(query, title=movie_title)
            return [record.data() for record in result]

if __name__ == "__main__":
    engine = CollaborativeEngine(URI, AUTH)
    try:
        # 1. Train the model (Create relationships)
        # You only need to run this ONCE (or periodically), not for every request.
        engine.run_gds_pipeline()
        
        # 2. Test the results
        target = "Toy Story"
        print(f"\n🤖 Collaborative Recommendations for: '{target}'")
        recs = engine.get_recommendations(target)
        for i, r in enumerate(recs, 1):
            print(f"{i}. {r['title']} (Score: {r['score']:.4f})")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Make sure you installed the GDS Plugin in Neo4j Desktop!")
    finally:
        engine.close()