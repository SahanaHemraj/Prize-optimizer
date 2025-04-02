"""
Database connection and session management for the price optimization system.
"""
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, scoped_session
from sqlalchemy.pool import QueuePool
from dotenv import load_dotenv

from app.data.schema import Base

# Load environment variables
load_dotenv()

# Database connection parameters
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "price_optimizer")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")

# Create the database URL
DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# Create the SQLAlchemy engine
engine = create_engine(
    DATABASE_URL,
    poolclass=QueuePool,
    pool_size=5,
    pool_recycle=3600,
    pool_pre_ping=True,
    echo=False  # Set to True for SQL query logging
)

# Create a sessionmaker
session_factory = sessionmaker(bind=engine)
Session = scoped_session(session_factory)

def init_db():
    """Initialize the database by creating all tables."""
    Base.metadata.create_all(engine)
    print("Database tables created.")

def get_session():
    """Get a database session."""
    session = Session()
    try:
        yield session
    finally:
        session.close()

def close_all_sessions():
    """Close all sessions."""
    Session.remove()

if __name__ == "__main__":
    # Create tables when this script is run directly
    init_db() 