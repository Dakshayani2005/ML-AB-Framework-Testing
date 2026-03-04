"""
FastAPI application for A/B testing ML models.
Implements traffic splitting, prediction logging, and statistical analysis endpoints.
"""
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from contextlib import asynccontextmanager
import time
import uuid
import random
import hashlib
import pickle
import os
import sqlite3
import json
import logging
import numpy as np
from datetime import datetime
from typing import List, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database configuration
DB_PATH = os.getenv("DATABASE_PATH", "/app/data/ab_test_logs.db")
os.makedirs(os.path.dirname(DB_PATH) if os.path.dirname(DB_PATH) else ".", exist_ok=True)

# Global models dictionary
models = {}

class PredictionRequest(BaseModel):
    """Input schema for prediction requests."""
    features: List[float]
    user_id: Optional[str] = None

class PredictionResponse(BaseModel):
    """Output schema for prediction responses."""
    request_id: str
    model_variant: str
    prediction: float
    prediction_probability: Optional[float] = None
    latency_ms: float
    timestamp: str

class MetricsResponse(BaseModel):
    """Schema for metrics response."""
    variant: str
    count: int
    mean_prediction: float
    std_prediction: float
    mean_latency: float
    p_value: Optional[float] = None

def init_db():
    """Initialize the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            request_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            model_variant TEXT NOT NULL,
            input_features TEXT NOT NULL,
            prediction REAL NOT NULL,
            prediction_probability REAL,
            latency_ms REAL NOT NULL,
            user_id TEXT
        )
    """)
    
    conn.commit()
    conn.close()
    logger.info(f"Database initialized at {DB_PATH}")

def load_models():
    """Load pre-trained models from pickle files."""
    global models
    model_dir = "/app/api/models"
    
    for variant in ["A", "B"]:
        model_file = os.path.join(model_dir, f"model_{variant}.pkl")
        try:
            with open(model_file, "rb") as f:
                data = pickle.load(f)
                # Handle both direct model and dict with model+scaler
                if isinstance(data, dict):
                    models[variant] = data
                else:
                    models[variant] = {"model": data, "scaler": None}
            logger.info(f"Loaded Model {variant}")
        except FileNotFoundError:
            logger.error(f"Model file not found: {model_file}")
            raise
        except Exception as e:
            logger.error(f"Error loading Model {variant}: {e}")
            raise

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage app lifecycle."""
    logger.info("Starting FastAPI application...")
    init_db()
    load_models()
    logger.info("Models loaded successfully")
    yield
    logger.info("Shutting down FastAPI application...")

app = FastAPI(
    title="A/B Testing ML Models API",
    description="Production-ready API for A/B testing ML model variants",
    version="1.0.0",
    lifespan=lifespan
)

def split_traffic(user_id: Optional[str] = None, split_ratio: float = 0.5) -> str:
    """
    Split traffic between model variants.
    If user_id is provided, use consistent SHA-256 hash-based assignment
    (deterministic across process restarts, unlike Python's built-in hash()).
    Otherwise, use random assignment.
    """
    if user_id:
        # SHA-256 is deterministic across restarts (unlike hash() which uses PYTHONHASHSEED)
        hash_bytes = hashlib.sha256(user_id.encode("utf-8")).digest()
        hash_int = int.from_bytes(hash_bytes[:4], "big")
        return "A" if (hash_int % 100) < (split_ratio * 100) else "B"
    else:
        # Random assignment for stateless requests
        return "A" if random.random() < split_ratio else "B"

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "models_loaded": len(models),
        "timestamp": datetime.utcnow().isoformat()
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Make a prediction using one of the model variants.
    Implements A/B traffic splitting and logs all predictions.
    """
    try:
        start_time = time.time()
        request_id = str(uuid.uuid4())
        
        # Assign model variant
        model_variant = split_traffic(request.user_id, split_ratio=0.5)
        
        if model_variant not in models:
            logger.error(f"Model variant {model_variant} not loaded")
            raise HTTPException(
                status_code=500,
                detail=f"Model variant {model_variant} not available"
            )
        
        # Get model info
        model_info = models[model_variant]
        model = model_info.get("model")
        scaler = model_info.get("scaler")
        
        # Preprocess features
        features = request.features
        if scaler:
            features = scaler.transform([features])[0].tolist()
        
        # Make prediction
        features_array = [features]
        prediction = model.predict(features_array)[0]
        
        # Get probability if available
        prediction_probability = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features_array)[0]
            prediction_probability = float(proba[1]) if len(proba) > 1 else float(proba[0])
        
        latency_ms = (time.time() - start_time) * 1000
        timestamp = datetime.utcnow().isoformat()
        
        # Log prediction to database
        try:
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO predictions 
                (request_id, timestamp, model_variant, input_features, prediction, 
                 prediction_probability, latency_ms, user_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    timestamp,
                    model_variant,
                    json.dumps(request.features),
                    float(prediction),
                    prediction_probability,
                    latency_ms,
                    request.user_id
                )
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Error logging prediction: {e}")
            # Don't fail the request if logging fails
        
        return PredictionResponse(
            request_id=request_id,
            model_variant=model_variant,
            prediction=float(prediction),
            prediction_probability=prediction_probability,
            latency_ms=latency_ms,
            timestamp=timestamp
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in prediction: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
async def get_metrics():
    """Get aggregated metrics for both model variants."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM predictions")
        columns = [description[0] for description in cursor.description]
        rows = cursor.fetchall()
        conn.close()
        
        if not rows:
            return {"error": "No prediction data available"}
        
        # Convert to list of dicts
        predictions = [dict(zip(columns, row)) for row in rows]
        
        # Group by variant
        variants = {}
        for pred in predictions:
            variant = pred['model_variant']
            if variant not in variants:
                variants[variant] = []
            variants[variant].append(pred)
        
        # Calculate metrics
        metrics = {}
        for variant, preds in variants.items():
            predictions_list = [p['prediction'] for p in preds]
            latencies_list = [p['latency_ms'] for p in preds]
            
            metrics[variant] = {
                "count": len(preds),
                "mean_prediction": float(np.mean(predictions_list)),
                "std_prediction": float(np.std(predictions_list)),
                "mean_latency_ms": float(np.mean(latencies_list)),
                "std_latency_ms": float(np.std(latencies_list)),
                "min_latency_ms": float(min(latencies_list)),
                "max_latency_ms": float(max(latencies_list))
            }
            
        
        return metrics
    
    except Exception as e:
        logger.error(f"Error retrieving metrics: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/logs")
async def get_logs(variant: Optional[str] = None, limit: int = 100):
    """Retrieve logged prediction data."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        if variant:
            cursor.execute(
                "SELECT * FROM predictions WHERE model_variant = ? ORDER BY timestamp DESC LIMIT ?",
                (variant, limit)
            )
        else:
            cursor.execute(
                "SELECT * FROM predictions ORDER BY timestamp DESC LIMIT ?",
                (limit,)
            )
        
        columns = [description[0] for description in cursor.description]
        rows = cursor.fetchall()
        conn.close()
        
        predictions = [dict(zip(columns, row)) for row in rows]
        return {"count": len(predictions), "predictions": predictions}
    
    except Exception as e:
        logger.error(f"Error retrieving logs: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats")
async def get_stats():
    """Get statistical summary of the A/B test."""
    try:
        return {
            "database_path": DB_PATH,
            "models_loaded": list(models.keys()),
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
