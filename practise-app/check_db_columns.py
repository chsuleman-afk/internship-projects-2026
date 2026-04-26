import os
from sqlalchemy import create_engine, inspect
from dotenv import load_dotenv

load_dotenv()

DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_NAME = os.getenv("DB_NAME")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT", "3306")

DATABASE_URL = f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

def check_columns():
    try:
        engine = create_engine(DATABASE_URL)
        inspector = inspect(engine)
        
        if "todos" not in inspector.get_table_names():
            print("Table 'todos' does not exist.")
            return

        columns = [col['name'] for col in inspector.get_columns("todos")]
        print(f"Columns in 'todos' table: {columns}")
        
        if "user_id" in columns:
            print("The 'user_id' column exists in the 'todos' table.")
        else:
            print("The 'user_id' column DOES NOT exist in the 'todos' table.")
            
    except Exception as e:
        print(f"Error connecting to database or inspecting table: {e}")

if __name__ == "__main__":
    check_columns()
