from neo4j import GraphDatabase

# --- CONFIGURATION ---
URI = "bolt://localhost:7687"
AUTH = ("neo4j", "95682441")  # <--- REPLACE WITH YOUR PASSWORD

class ContentEngine:
    def __init__(self, uri, auth):
        self.driver = GraphDatabase.driver(uri, auth=auth)

    def close(self):
        self.driver.close()

    def get_similar_movies(self, movie_title, limit=10):
        """
        Finds movies with the highest Jaccard Similarity of Genres.
        1. Match target movie and its genres.
        2. Find other movies sharing those genres.
        3. Calculate Jaccard Score = Intersection / Union.
        """
        query = """
        MATCH (m:Movie {title: $title})-[:IN_GENRE]->(g:Genre)
        WITH m, collect(id(g)) AS m_genre_ids, count(g) AS m_genre_count
        
        MATCH (m)-[:IN_GENRE]->(g)<-[:IN_GENRE]-(other:Movie)
        WITH m, m_genre_ids, m_genre_count, other, collect(id(g)) AS intersection_ids, count(g) AS intersection_count
        
        MATCH (other)-[:IN_GENRE]->(og)
        WITH m, other, intersection_count, m_genre_count, count(og) AS other_genre_count
        
        WITH other, intersection_count,
             (m_genre_count + other_genre_count - intersection_count) AS union_count
             
        WITH other, (1.0 * intersection_count / union_count) AS score
        
        RETURN other.title AS title, score
        ORDER BY score DESC, other.title ASC
        LIMIT toInteger($limit)
        """
        
        with self.driver.session() as session:
            result = session.run(query, title=movie_title, limit=limit)
            return [record.data() for record in result]

if __name__ == "__main__":
    # TEST ZONE
    engine = ContentEngine(URI, AUTH)
    
    # Pick a movie that definitely exists
    target = "Toy Story" 
    print(f"🎥 Content-Based Recommendations for: '{target}'")
    print("-" * 50)
    
    try:
        recs = engine.get_similar_movies(target)
        if not recs:
            print("No recommendations found. Check if exact title exists.")
        
        for i, r in enumerate(recs, 1):
            print(f"{i}. {r['title']} (Similarity: {r['score']:.2f})")
            
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        engine.close()