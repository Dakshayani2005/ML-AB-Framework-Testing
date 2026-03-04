# A/B Testing Framework for ML Models

A production-ready system for comparing and evaluating multiple machine learning model variants in a live environment using statistical rigor and data-driven decision making.

## 🎯 Overview

This framework provides a complete end-to-end solution for A/B testing in machine learning:

- **REST API** for serving multiple model variants with automatic traffic splitting
- **Persistent logging** of all predictions with detailed metrics
- **Statistical analysis** pipeline with significance testing
- **Interactive dashboard** for visualizing results and making decisions
- **Automated testing** to ensure system reliability
- **Docker containerization** for easy deployment and scaling

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [API Documentation](#api-documentation)
- [Analysis Pipeline](#analysis-pipeline)
- [Dashboard](#dashboard)
- [Testing](#testing)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Performance Metrics](#performance-metrics)

## ✨ Features

### Core Features
- ✅ **Multi-Model Serving**: Serve multiple model variants simultaneously
- ✅ **Intelligent Traffic Splitting**: Random or user-consistent traffic allocation
- ✅ **Request Logging**: Comprehensive logging with request ID, latency, predictions
- ✅ **Statistical Testing**: Multiple significance tests (t-test, Mann-Whitney U, Chi-squared)
- ✅ **Performance Metrics**: Latency, accuracy, prediction distribution analysis
- ✅ **Interactive Dashboard**: Real-time visualization of test results
- ✅ **Automated Testing**: Unit tests with 40+ test cases
- ✅ **Docker Ready**: Complete containerization with docker-compose

### Advanced Features
- **Consistent User Assignment**: Hash-based model variant assignment per user
- **Effect Size Calculation**: Cohen's d for evaluating practical significance
- **Data Explorer**: Interactive data browser in dashboard
- **Health Checks**: Built-in API health monitoring
- **Error Handling**: Graceful error handling and logging

## 📁 Project Structure

```
.
├── api/                          # FastAPI application
│   ├── main.py                   # Main application code
│   ├── requirements.txt           # Python dependencies
│   └── models/                    # Serialized model files
│       ├── model_A.pkl           # Logistic Regression variant
│       └── model_B.pkl           # XGBoost variant
├── analysis/                      # Analysis and reporting
│   ├── run_analysis.py           # Statistical analysis pipeline
│   ├── dashboard.py              # Streamlit dashboard
│   └── results.json              # Analysis results (generated)
├── tests/                         # Test suite
│   ├── test_api.py               # Comprehensive unit tests
│   └── generate_test_data.py     # Test data generation
├── data/                          # Data directory (persistent)
│   └── ab_test_logs.db           # SQLite database
├── train_models.py                # Model training script
├── Dockerfile                     # Container definition
├── docker-compose.yml             # Multi-container orchestration
├── submission.yml                 # Automated deployment script
├── requirements.txt               # Root dependencies
└── README.md                      # This file
```

## 🚀 Quick Start

### Prerequisites
- Docker & Docker Compose (recommended)
- Python 3.9+ (for local development)
- 2GB RAM minimum
- 500MB disk space

### Option 1: Using Docker (Recommended)

```bash
# Clone or navigate to project directory
cd ML\ AB\ Framework\ Testing

# Complete setup and deployment
bash submission.yml full

# Access services:
# API: http://localhost:8000
# Dashboard: http://localhost:8501
# API Docs: http://localhost:8000/docs
```

### Option 2: Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Train models
python train_models.py

# Run API locally
uvicorn api.main:app --reload --port 8000

# In another terminal, generate test data
python tests/generate_test_data.py

# Run analysis
python analysis/run_analysis.py

# Start dashboard
streamlit run analysis/dashboard.py
```

### Manual Step-by-Step

```bash
# 1. Setup
bash submission.yml setup

# 2. Deploy
bash submission.yml deploy

# 3. Run tests
bash submission.yml test

# 4. Generate test data
bash submission.yml generate_data

# 5. Run analysis
bash submission.yml analyze

# 6. Validate
bash submission.yml validate
```

## 🏗️ Architecture

### System Components

```
┌─────────────────┐
│   Client/User   │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────┐
│     FastAPI Application             │
│  ┌─────────────────────────────┐    │
│  │  Traffic Splitter (50/50)   │    │
│  │  - Random assignment        │    │
│  │  - User-consistent hashing  │    │
│  └──────────────┬──────────────┘    │
│                 │                    │
│     ┌───────────┴───────────┐        │
│     ▼                       ▼        │
│  Model A              Model B        │
│  (Logistic Regr.)    (XGBoost)       │
│                                      │
│  ┌──────────────────────────────┐   │
│  │   Request Logger             │   │
│  │   - Request ID               │   │
│  │   - Timestamp                │   │
│  │   - Model variant            │   │
│  │   - Prediction & Latency     │   │
│  └──────────────┬───────────────┘   │
└─────────────────┼────────────────────┘
                  │
                  ▼
        ┌──────────────────┐
        │  SQLite Database │
        │ ab_test_logs.db  │
        └──────────────────┘
                  │
        ┌─────────┴─────────┐
        ▼                   ▼
  ┌──────────────┐  ┌──────────────┐
  │   Analysis   │  │  Dashboard   │
  │   Pipeline   │  │  (Streamlit) │
  └──────────────┘  └──────────────┘
```

### Data Flow

1. **Request**: Client sends prediction request with features
2. **Traffic Splitting**: System assigns model variant (A or B)
3. **Prediction**: Selected model processes features
4. **Logging**: Complete request/response logged to database
5. **Response**: Results returned to client
6. **Analysis**: Offline analysis of accumulated data
7. **Visualization**: Dashboard displays results and recommendations

## 📡 API Documentation

### Base URL
```
http://localhost:8000
```

### Endpoints

#### 1. Health Check
```http
GET /health
```
Check API status and model availability.

**Response:**
```json
{
  "status": "healthy",
  "models_loaded": 2,
  "timestamp": "2024-01-15T10:30:45.123456"
}
```

#### 2. Make Prediction
```http
POST /predict
Content-Type: application/json

{
  "features": [1.0, 2.0, 3.0, ...],
  "user_id": "optional_user_123"
}
```

**Parameters:**
- `features` (list[float], required): Input features for prediction
- `user_id` (str, optional): User ID for consistent model assignment

**Response:**
```json
{
  "request_id": "uuid-string",
  "model_variant": "A",
  "prediction": 0.8234,
  "prediction_probability": 0.8234,
  "latency_ms": 12.34,
  "timestamp": "2024-01-15T10:30:45.123456"
}
```

#### 3. Get Metrics
```http
GET /metrics
```
Get aggregated performance metrics for both models.

**Response:**
```json
{
  "A": {
    "count": 250,
    "mean_prediction": 0.62,
    "std_prediction": 0.15,
    "mean_latency_ms": 10.5,
    "std_latency_ms": 2.3,
    "min_latency_ms": 5.2,
    "max_latency_ms": 28.4
  },
  "B": {
    "count": 250,
    ...
  }
}
```

#### 4. Get Logs
```http
GET /logs?variant=A&limit=100
```
Retrieve prediction logs with optional filtering.

**Parameters:**
- `variant` (str, optional): Filter by model variant (A or B)
- `limit` (int, optional): Maximum records to return (default: 100)

**Response:**
```json
{
  "count": 100,
  "predictions": [
    {
      "request_id": "uuid",
      "timestamp": "2024-01-15T10:30:45",
      "model_variant": "A",
      "input_features": "[1.0, 2.0, ...]",
      "prediction": 0.8234,
      "prediction_probability": 0.8234,
      "latency_ms": 12.34,
      "user_id": "user_123"
    },
    ...
  ]
}
```

#### 5. Get Stats
```http
GET /stats
```
Get system statistics.

**Response:**
```json
{
  "database_path": "/app/data/ab_test_logs.db",
  "models_loaded": ["A", "B"],
  "timestamp": "2024-01-15T10:30:45.123456"
}
```

### Interactive API Documentation
When API is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 📊 Analysis Pipeline

### Overview
The analysis pipeline processes logged prediction data and performs statistical testing to determine if observed differences between models are statistically significant.

### Process

1. **Data Loading**: Read all predictions from database
2. **Metric Calculation**: 
   - Mean, std, median predictions
   - Mean, std, median latencies
   - Prediction probabilities
3. **Statistical Tests**:
   - **T-Test**: Independent samples t-test on latency and predictions
   - **Mann-Whitney U**: Non-parametric test on distributions
   - **Chi-Squared**: Test on discretized prediction distributions
   - **Cohen's d**: Effect size calculation
4. **Recommendation**: Generate winner recommendation with confidence score

### Running Analysis

```bash
# Docker
docker-compose exec api python analysis/run_analysis.py

# Local
python analysis/run_analysis.py
```

### Output
```
================================================================================
A/B TEST ANALYSIS REPORT
================================================================================

Total predictions: 500
Models tested: A, B

--------------------------------------------------------------------------------
PERFORMANCE METRICS
--------------------------------------------------------------------------------

MODEL_A
- count: 250
- mean_prediction: 0.6234
- std_prediction: 0.1523
- mean_latency_ms: 10.45
- std_latency_ms: 2.30
...

MODEL_B
- count: 250
- mean_prediction: 0.6189
- std_prediction: 0.1587
- mean_latency_ms: 9.87
- std_latency_ms: 2.15
...

--------------------------------------------------------------------------------
STATISTICAL SIGNIFICANCE TESTS
--------------------------------------------------------------------------------

Independent T-Test (Latency)
  t_statistic: 1.8234
  p_value: 0.0687
  significant: False
  interpretation: No significant difference in latency

...

--------------------------------------------------------------------------------
RECOMMENDATION
--------------------------------------------------------------------------------

Recommended Model: B
Confidence: 65.0%

Reasoning:
  1. Model B has lower latency (p=0.0687)
  2. Good sample balance (A:250, B:250)
```

## 📈 Dashboard

### Features
- **Real-time metrics** visualization
- **Side-by-side model comparison**
- **Statistical test results** and p-values
- **Interactive data explorer**
- **Recommendation with confidence score**
- **Performance trend analysis**

### Accessing Dashboard
```bash
# Start dashboard
docker-compose exec api streamlit run analysis/dashboard.py --server.port=8501

# Access at:
# http://localhost:8501
```

### Dashboard Sections

1. **Summary Metrics**
   - Total predictions
   - Traffic split per model
   - Traffic balance percentage

2. **Performance Comparison**
   - Latency comparison (with error bars)
   - Prediction distribution
   - Detailed metrics table

3. **Statistical Significance Tests**
   - P-values for each test
   - Interpretation of results
   - Detailed test statistics

4. **Recommendation**
   - Winning model
   - Confidence level
   - Reasoning with specific metrics
   - Recommended actions

5. **Data Explorer**
   - Filter by model variant
   - Adjust display limit
   - Interactive data table

## 🧪 Testing

### Test Suite
The project includes 40+ unit tests covering:

- **Traffic Splitting**: Distribution, consistency, ratio testing
- **Prediction Endpoint**: Response validation, input handling
- **Database Logging**: Data integrity, concurrent writes
- **Traffic Distribution**: Balance over time, variant coverage
- **Error Handling**: Invalid inputs, missing models, edge cases
- **Database Schema**: Table creation, column validation
- **Concurrency**: Concurrent request handling

### Running Tests

```bash
# Docker
docker-compose exec api pytest tests/test_api.py -v

# Local
pytest tests/test_api.py -v

# With coverage
pytest tests/test_api.py --cov=api --cov-report=html

# Specific test
pytest tests/test_api.py::TestTrafficSplitting -v
```

### Test Results
```
======================================== test session starts =========================================
collected 40 items

tests/test_api.py::TestTrafficSplitting::test_random_split_distribution PASSED
tests/test_api.py::TestTrafficSplitting::test_consistent_user_splitting PASSED
tests/test_api.py::TestTrafficSplitting::test_different_users_different_variants PASSED
tests/test_api.py::TestTrafficSplitting::test_split_ratio_parameter PASSED
tests/test_api.py::TestPredictionEndpoint::test_predict_successful_response PASSED
...
======================================== 40 passed in 2.34s =========================================
```

## ⚙️ Configuration

### Environment Variables

```bash
# Database configuration
DATABASE_PATH=/app/data/ab_test_logs.db

# API configuration
API_HOST=0.0.0.0
API_PORT=8000

# Traffic splitting
SPLIT_RATIO=0.5  # 50/50 split
```

### Docker Compose Configuration

Services can be controlled via docker-compose:

```bash
# Start all services
docker-compose up -d

# Start only API
docker-compose up -d api

# Start with dashboard
docker-compose --profile dashboard up -d

# View logs
docker-compose logs -f api

# Stop services
docker-compose down

# Stop and remove volumes
docker-compose down -v
```

### Model Configuration

Models are loaded from `api/models/`:
- `model_A.pkl`: Logistic Regression variant
- `model_B.pkl`: XGBoost variant

To use different models:
1. Train and serialize your models
2. Replace the pickle files in `api/models/`
3. Ensure models have `predict()` and optionally `predict_proba()` methods

## 🔧 Troubleshooting

### API won't start
```bash
# Check logs
docker-compose logs api

# Common issues:
# - Port 8000 already in use: Change port mapping in docker-compose.yml
# - Model files missing: Run python train_models.py
# - Database permissions: Check data/ directory permissions
```

### Tests failing
```bash
# Run tests with verbose output
pytest tests/test_api.py -vv

# Run specific failing test
pytest tests/test_api.py::TestPredictionEndpoint::test_predict_successful_response -vv

# Common issues:
# - Models not loaded: Ensure model files exist in api/models/
# - Port conflicts: Make sure port 8000 is available
# - Database locked: Stop other processes using the database
```

### Dashboard not loading
```bash
# Check if analysis has been run
ls -la analysis/results.json

# If missing, run analysis
docker-compose exec api python analysis/run_analysis.py

# Check dashboard logs
docker-compose logs dashboard
```

### No predictions in database
```bash
# Generate test data
docker-compose exec api python tests/generate_test_data.py

# Or use Python
python -c "
import requests
for i in range(100):
    requests.post('http://localhost:8000/predict', 
                  json={'features': [1.0]*30})
"
```

## 📊 Performance Metrics

### Expected Performance

| Metric | Expected Value |
|--------|-----------------|
| Prediction Latency | 5-30ms |
| API Throughput | 100+ req/s |
| Database Query Time | <100ms |
| Traffic Split Balance | >80% (ratio) |
| Test Coverage | >90% |
| Container Startup | <30s |

### Optimization Tips

1. **Enable caching** for frequently accessed data
2. **Use connection pooling** for database access
3. **Implement request batching** for high-volume scenarios
4. **Monitor memory usage** for long-running systems
5. **Use production ASGI server** (Gunicorn + Uvicorn)

## 📝 API Examples

### Python
```python
import requests

# Make prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "features": [1.0, 2.0, 3.0, ...],
        "user_id": "user_123"
    }
)

result = response.json()
print(f"Model: {result['model_variant']}")
print(f"Prediction: {result['prediction']:.4f}")
print(f"Latency: {result['latency_ms']:.2f}ms")
```

### cURL
```bash
# Make prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [1.0, 2.0, 3.0]}'

# Get metrics
curl http://localhost:8000/metrics

# Get logs
curl "http://localhost:8000/logs?variant=A&limit=10"
```

### JavaScript/Node.js
```javascript
const response = await fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    features: [1.0, 2.0, 3.0],
    user_id: 'user_123'
  })
});

const result = await response.json();
console.log(`Model ${result.model_variant}: ${result.prediction}`);
```

## 📚 Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [SQLite Documentation](https://www.sqlite.org/docs.html)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Statistical Testing with SciPy](https://docs.scipy.org/doc/scipy/reference/stats.html)

## 📄 License

This project is provided as-is for educational and commercial use.

## 🤝 Support

For issues and questions:
1. Check the Troubleshooting section
2. Review logs: `docker-compose logs -f api`
3. Run tests: `pytest tests/test_api.py -v`
4. Check API docs: http://localhost:8000/docs

---


Last Updated: January 2024
Version: 1.0.0
