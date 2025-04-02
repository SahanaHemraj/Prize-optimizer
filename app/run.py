"""
Main run script for the price optimization system.

This script provides a command-line interface to run different components of the system.
"""
import os
import sys
import argparse
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def generate_sample_data():
    """Generate sample data for testing."""
    logger.info("Generating sample data...")
    from app.utils.sample_data_generator import SampleDataGenerator
    
    generator = SampleDataGenerator(
        num_products=50,      # Number of products
        num_competitors=3,    # Number of competitors
        days_of_history=180   # Days of historical data
    )
    
    data_files = generator.generate_all_data()
    logger.info("Sample data generation completed")
    
    return data_files

def process_data():
    """Process data and load it into the database."""
    logger.info("Processing data...")
    from app.data.processor import main as process_main
    
    process_main()
    logger.info("Data processing completed")

def train_models():
    """Train price optimization models."""
    logger.info("Training models...")
    from app.models.trainer import main as train_main
    
    train_main()
    logger.info("Model training completed")

def optimize_prices():
    """Run price optimization."""
    logger.info("Optimizing prices...")
    from app.models.optimizer import main as optimize_main
    
    optimize_main()
    logger.info("Price optimization completed")

def generate_visualizations():
    """Generate data visualizations."""
    logger.info("Generating visualizations...")
    from app.visualization.dashboard import main as visualization_main
    
    visualization_main()
    logger.info("Visualization generation completed")

def run_api_server():
    """Run the API server."""
    logger.info("Starting API server...")
    from app.api.server import main as api_main
    
    api_main()
    # This function does not return until the server is stopped

def run_all():
    """Run the complete pipeline."""
    logger.info("Running the complete price optimization pipeline...")
    
    # Generate sample data
    generate_sample_data()
    
    # Process data
    process_data()
    
    # Train models
    train_models()
    
    # Optimize prices
    optimize_prices()
    
    # Generate visualizations
    generate_visualizations()
    
    # Start API server
    run_api_server()

def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(description='Price Optimization System')
    parser.add_argument('action', choices=[
        'generate-data', 
        'process-data', 
        'train-models', 
        'optimize-prices', 
        'generate-visualizations', 
        'run-api',
        'run-all'
    ], help='Action to perform')
    
    args = parser.parse_args()
    
    # Execute the selected action
    if args.action == 'generate-data':
        generate_sample_data()
    elif args.action == 'process-data':
        process_data()
    elif args.action == 'train-models':
        train_models()
    elif args.action == 'optimize-prices':
        optimize_prices()
    elif args.action == 'generate-visualizations':
        generate_visualizations()
    elif args.action == 'run-api':
        run_api_server()
    elif args.action == 'run-all':
        run_all()

if __name__ == "__main__":
    main() 