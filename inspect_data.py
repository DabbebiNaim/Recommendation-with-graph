import pandas as pd
import os

def inspect(filename):
    path = os.path.join("data", "processed", filename)
    if not os.path.exists(path):
        print(f"⚠️ File not found: {path}")
        return

    print(f"\n🔎 INSPECTING: {filename}")
    print("=" * 40)
    
    df = pd.read_csv(path)
    
    # Show first 5 rows
    print("HEAD (First 5 rows):")
    print(df.head())
    
    # Show data types and missing values
    print("\nINFO:")
    print(df.info())
    
    # Show basic stats for numeric columns
    print("\nSTATS:")
    print(df.describe().round(2))

if __name__ == "__main__":
    # Inspect the two main files
    inspect("movies.csv")
    inspect("ratings.csv")