# db_connection.py

import pymongo
import os

def get_mongo_collection():
    """
    Establishes a connection to MongoDB and returns the collection object.
    It's recommended to use environment variables for the MONGO_URI in production.
    """
    # Replace with your MongoDB connection string if not using localhost
    MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
    
    try:
        client = pymongo.MongoClient(MONGO_URI)
        # You can test the connection
        client.admin.command('ping') 
    except pymongo.errors.ConnectionFailure as e:
        print(f"Could not connect to MongoDB: {e}")
        return None

    db = client["welldoc_chat_db"] # Your database name
    collection = db["chat_sessions"] # Your collection name
    
    return collection