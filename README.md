# Dynamic Pricing Optimization System

A machine learning-based system for optimizing product pricing in retail businesses based on demand patterns, seasonality, competitor pricing, and other market factors.

## Features

- **Data Processing Pipeline**: Automated ingestion and preprocessing of sales and competitor pricing data
- **ML-Powered Price Prediction**: Time-series forecasting and regression models to predict optimal pricing
- **Real-time Price Adjustments**: API endpoints for retrieving pricing recommendations
- **Interactive Dashboard**: Visualization tools for pricing analytics and decision support
- **AWS Integration**: Serverless data processing using AWS Lambda

## Project Structure

```
price-optimizer/
├── app/
│   ├── data/         # Data ingestion, processing, and storage
│   ├── models/       # Machine learning models for price optimization
│   ├── api/          # API endpoints for price recommendations
│   ├── utils/        # Helper functions and utilities
│   └── visualization/ # Dashboard and visualization components
├── data/             # Sample data directory (generated)
├── models/           # Saved model files (generated)
├── visualizations/   # Generated visualization files
├── requirements.txt  # Project dependencies
└── README.md         # Project documentation
```

## Setup and Installation

1. Clone the repository:
   ```
   git clone https://github.com/dhushyanth-h-m/price-optimizer
   cd price-optimizer
   ```

2. Create a virtual environment and install dependencies:
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Set up the database:
   - Create a PostgreSQL database
   - Copy `.env.example` to `.env` and configure database connection
   ```
   cp .env.example .env
   # Edit .env with your database credentials
   ```

## Running the System

The application comes with a command-line interface to run different components:

### Generate Sample Data

To generate sample data for testing:

```
python -m app.run generate-data
```

This creates sample product data, sales history, competitor prices, and market factors in the `data/` directory.

### Process Data

To process data and load it into the database:

```
python -m app.run process-data
```

This processes the data in the `data/` directory and loads it into the PostgreSQL database.

### Train Models

To train the price optimization models:

```
python -m app.run train-models
```

This trains both demand forecasting and price optimization models using the data in the database.

### Optimize Prices

To run price optimization for products:

```
python -m app.run optimize-prices
```

This generates price recommendations for products based on the trained models.

### Generate Visualizations

To generate data visualizations:

```
python -m app.run generate-visualizations
```

This creates visualizations for price history, demand curves, and revenue optimization in the `visualizations/` directory.

### Run API Server

To start the API server:

```
python -m app.run run-api
```

This starts the Flask API server that provides endpoints for price recommendations.

### Run Complete Pipeline

To run the complete pipeline:

```
python -m app.run run-all
```

This executes all of the above steps in sequence.

## API Endpoints

The API server provides the following endpoints:

- `GET /products` - List all products
- `GET /products/<product_id>` - Get details for a specific product
- `POST /products` - Create a new product
- `PUT /products/<product_id>` - Update a product

- `POST /optimize` - Optimize prices for all products
- `POST /optimize/<product_id>` - Optimize price for a specific product
- `GET /optimize/<product_id>` - Get optimization history for a product

- `GET /recommendations` - List recent price recommendations
- `GET /recommendations/<recommendation_id>` - Get a specific recommendation
- `POST /recommendations/<recommendation_id>` - Apply a recommendation

- `POST /train` - Trigger model training
- `POST /sales` - Add new sales data
- `POST /competitor-prices` - Add new competitor price data

## AWS Lambda Deployment

The system includes a Lambda handler for automated price optimization on AWS.

To deploy to AWS Lambda:

1. Package the application:
   ```
   pip install -r requirements.txt -t package/
   cp -r app/ package/
   cd package
   zip -r ../price-optimizer-lambda.zip .
   ```

2. Upload the ZIP file to AWS Lambda through the AWS Console or AWS CLI:
   ```
   aws lambda create-function \
     --function-name price-optimizer \
     --runtime python3.9 \
     --handler app.api.lambda_handler.lambda_handler \
     --zip-file fileb://price-optimizer-lambda.zip \
     --role your-lambda-execution-role-arn
   ```

3. Configure environment variables in the Lambda console, including your database credentials.

4. Set up a CloudWatch Events rule to trigger the Lambda function on a schedule:
   ```
   aws events put-rule \
     --name daily-price-optimization \
     --schedule-expression "cron(0 0 * * ? *)"
   ```

5. Connect the rule to your Lambda function:
   ```
   aws lambda add-permission \
     --function-name price-optimizer \
     --statement-id daily-price-optimization \
     --action "lambda:InvokeFunction" \
     --principal events.amazonaws.com \
     --source-arn your-rule-arn
   ```

## Tableau Integration

The visualization module generates image files that can be imported into Tableau for interactive dashboards. Alternatively, you can connect Tableau directly to the PostgreSQL database:

1. In Tableau, create a new PostgreSQL connection
2. Enter your database credentials
3. Load the tables from the `price_optimizer` database
4. Create visualizations using the following tables:
   - `products`
   - `sales`
   - `competitor_prices`
   - `price_recommendations`
   - `market_factors`

## Future Enhancements

- Implement more sophisticated demand forecasting models (e.g., LSTM networks)
- Add support for more complex pricing strategies (e.g., bundling, tiered pricing)
- Integrate with e-commerce platforms for automated price updates
- Implement A/B testing for price recommendations
- Add real-time competitor price monitoring

## License

MIT
