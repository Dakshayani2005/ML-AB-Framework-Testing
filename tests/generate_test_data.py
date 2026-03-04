"""
Generate test data by making requests to the API.
Used for testing and demonstrating the A/B testing framework.
"""
import requests
import json
import time
import random
from typing import List
import sys

API_URL = "http://localhost:8000"

def generate_random_features(num_features: int = 30) -> List[float]:
    """Generate random features for prediction."""
    return [random.uniform(0, 1) for _ in range(num_features)]

def make_prediction(features: List[float], user_id: str = None) -> dict:
    """Make a prediction request to the API."""
    payload = {"features": features}
    if user_id:
        payload["user_id"] = user_id
    
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=payload,
            timeout=5
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error making prediction: {e}")
        return None

def generate_test_data(num_requests: int = 200, with_users: bool = True):
    """Generate test data by making predictions."""
    print(f"Generating {num_requests} test predictions...")
    print(f"API URL: {API_URL}\n")
    
    success_count = 0
    error_count = 0
    
    # Generate user IDs if using consistent assignment
    user_ids = [f"user_{i}" for i in range(num_requests // 3)] if with_users else [None] * num_requests
    
    for i in range(num_requests):
        # Generate features
        features = generate_random_features(30)
        
        # Select user_id (cycling through the list)
        user_id = random.choice(user_ids) if user_ids[0] else None
        
        # Make prediction
        result = make_prediction(features, user_id)
        
        if result:
            success_count += 1
            variant = result.get("model_variant", "unknown")
            latency = result.get("latency_ms", 0)
            prediction = result.get("prediction", 0)
            
            print(f"[{i+1}/{num_requests}] ✓ Model {variant} | "
                  f"Prediction: {prediction:.4f} | Latency: {latency:.2f}ms")
        else:
            error_count += 1
            print(f"[{i+1}/{num_requests}] ✗ Failed")
        
        # Small delay
        time.sleep(0.01)
    
    print(f"\n{'='*80}")
    print(f"Test Data Generation Complete!")
    print(f"Successful: {success_count}/{num_requests}")
    print(f"Failed: {error_count}/{num_requests}")
    print(f"{'='*80}\n")
    
    return success_count, error_count

def check_api_health():
    """Check if API is running."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        if response.status_code == 200:
            print("✓ API is healthy")
            return True
        else:
            print("✗ API returned non-200 status")
            return False
    except requests.exceptions.RequestException:
        print("✗ API is not responding")
        print(f"  Make sure the API is running at {API_URL}")
        return False

if __name__ == "__main__":
    # Check if API is running
    if not check_api_health():
        print("\nPlease start the API first:")
        print("  docker-compose up -d api")
        print("  # or for local development:")
        print("  uvicorn api.main:app --reload --port 8000")
        sys.exit(1)
    
    print()
    
    # Generate test data
    num_requests = int(input("Number of test predictions (default 200): ") or "200")
    generate_test_data(num_requests=num_requests, with_users=True)
