from neo4j import GraphDatabase
import time

# --- CONFIGURATION ---
URI = "bolt://localhost:7687"
AUTH = ("neo4j", "password")  # <--- REPLACE 'password' WITH YOUR ACTUAL PASSWORD

class MovieGraphBuilder:
    def __init__(self, uri, auth):
        self.driver = GraphDatabase.driver(uri, auth=auth)

    def close(self):
        self.driver.close()

    def run_query(self, query, parameters=None):
        with self.driver.session() as session:
            result = session.run(query, parameters)
            return [record for record in result]

    def build_graph(self):
        print("🚀 Starting Graph Construction...")
        
        # 1. Create Constraints (Crucial for import speed and data integrity)
        print("... Creating Constraints & Indexes")
        queries = [
            "CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:User) REQUIRE u.userId IS UNIQUE",
            "CREATE CONSTRAINT movie_id IF NOT EXISTS FOR (m:Movie) REQUIRE m.movieId IS UNIQUE",
            "CREATE CONSTRAINT genre_name IF NOT EXISTS FOR (g:Genre) REQUIRE g.name IS UNIQUE",
            "CREATE INDEX movie_title IF NOT EXISTS FOR (m:Movie) ON (m.title)"
        ]
        for q in queries:
            self.run_query(q)

        # 2. Ingest Movies and Create Genre Relationships
        # We split the 'genres' string (e.g., "Action|Adventure") into specific nodes
        print("... Loading Movies & Genres")
        query_movies = """
        LOAD CSV WITH HEADERS FROM 'file:///movies.csv' AS row
        MERGE (m:Movie {movieId: row.movieId})
        SET m.title = row.title, 
            m.year = toInteger(row.year)
        
        WITH m, row
        UNWIND split(row.genres, '|') AS genre
        WITH m, genre
        WHERE genre <> ''
        MERGE (g:Genre {name: genre})
        MERGE (m)-[:IN_GENRE]->(g)
        """
        self.run_query(query_movies)

        # 3. Ingest Users and Ratings
        print("... Loading Users & Ratings (This takes the longest)")
        query_ratings = """
        LOAD CSV WITH HEADERS FROM 'file:///ratings.csv' AS row
        MERGE (u:User {userId: row.userId})
        
        WITH u, row
        MATCH (m:Movie {movieId: row.movieId})
        
        MERGE (u)-[r:RATED]->(m)
        SET r.rating = toFloat(row.rating),
            r.timestamp = toInteger(row.timestamp)
        """
        self.run_query(query_ratings)

        print("✅ Graph Construction Complete!")

    def validate_graph(self):
        print("\n📊 Graph Statistics:")
        try:
            count_movies = self.run_query("MATCH (m:Movie) RETURN count(m) as count")[0]["count"]
            count_users = self.run_query("MATCH (u:User) RETURN count(u) as count")[0]["count"]
            count_ratings = self.run_query("MATCH ()-[r:RATED]->() RETURN count(r) as count")[0]["count"]
            count_genres = self.run_query("MATCH (g:Genre) RETURN count(g) as count")[0]["count"]
            
            print(f"   Movies:  {count_movies}")
            print(f"   Users:   {count_users}")
            print(f"   Genres:  {count_genres}")
            print(f"   Ratings: {count_ratings}")
        except Exception as e:
            print(f"Could not validate: {e}")

if __name__ == "__main__":
    builder = MovieGraphBuilder(URI, AUTH)
    try:
        builder.build_graph()
        builder.validate_graph()
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Did you update the password in the script?")
    finally:
        builder.close()