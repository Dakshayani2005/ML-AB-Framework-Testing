"""
A/B Test Analysis Pipeline
Analyzes logged prediction data, computes metrics, and performs statistical tests.
"""
import sqlite3
import pandas as pd
import numpy as np
from scipy import stats
import json
import os
from datetime import datetime

DB_PATH = os.getenv("DATABASE_PATH", "/app/data/ab_test_logs.db")

def load_predictions():
    """Load predictions from database."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM predictions", conn)
    conn.close()
    return df

def compute_metrics(df):
    """Compute performance metrics for each model variant."""
    results = {}
    
    for variant in ["A", "B"]:
        variant_data = df[df['model_variant'] == variant]
        
        if len(variant_data) == 0:
            print(f"No data for Model {variant}")
            continue
        
        predictions = variant_data['prediction'].values
        latencies = variant_data['latency_ms'].values
        probabilities = variant_data['prediction_probability'].dropna().values
        
        results[f"model_{variant}"] = {
            "count": len(variant_data),
            "mean_prediction": float(np.mean(predictions)),
            "std_prediction": float(np.std(predictions)),
            "median_prediction": float(np.median(predictions)),
            "min_prediction": float(np.min(predictions)),
            "max_prediction": float(np.max(predictions)),
            "mean_latency_ms": float(np.mean(latencies)),
            "std_latency_ms": float(np.std(latencies)),
            "median_latency_ms": float(np.median(latencies)),
            "min_latency_ms": float(np.min(latencies)),
            "max_latency_ms": float(np.max(latencies)),
        }
        
        if len(probabilities) > 0:
            results[f"model_{variant}"]["mean_probability"] = float(np.mean(probabilities))
            results[f"model_{variant}"]["std_probability"] = float(np.std(probabilities))
    
    return results

def perform_statistical_tests(df):
    """Perform statistical significance tests between model variants."""
    tests_results = {}
    
    # Filter data for each variant
    df_a = df[df['model_variant'] == 'A']
    df_b = df[df['model_variant'] == 'B']
    
    if len(df_a) < 2 or len(df_b) < 2:
        print("Insufficient data for statistical tests (need at least 2 samples per group)")
        return tests_results
    
    # Test 1: T-test on latency
    try:
        t_stat, p_val = stats.ttest_ind(df_a['latency_ms'], df_b['latency_ms'], equal_var=False)
        tests_results['latency_ttest'] = {
            "test_name": "Independent T-Test (Latency)",
            "t_statistic": float(t_stat),
            "p_value": float(p_val),
            "significant": float(p_val) < 0.05,
            "interpretation": "Significant difference in latency" if p_val < 0.05 else "No significant difference in latency"
        }
    except Exception as e:
        print(f"Error in latency t-test: {e}")
    
    # Test 2: T-test on predictions
    try:
        t_stat, p_val = stats.ttest_ind(df_a['prediction'].values, df_b['prediction'].values, equal_var=False)
        tests_results['prediction_ttest'] = {
            "test_name": "Independent T-Test (Predictions)",
            "t_statistic": float(t_stat),
            "p_value": float(p_val),
            "significant": float(p_val) < 0.05,
            "interpretation": "Significant difference in predictions" if p_val < 0.05 else "No significant difference in predictions"
        }
    except Exception as e:
        print(f"Error in prediction t-test: {e}")
    
    # Test 3: Mann-Whitney U test (non-parametric alternative)
    try:
        u_stat, p_val = stats.mannwhitneyu(df_a['latency_ms'], df_b['latency_ms'], alternative='two-sided')
        tests_results['latency_mannwhitneyu'] = {
            "test_name": "Mann-Whitney U Test (Latency)",
            "u_statistic": float(u_stat),
            "p_value": float(p_val),
            "significant": float(p_val) < 0.05,
            "interpretation": "Significant difference in latency distributions" if p_val < 0.05 else "No significant difference in latency distributions"
        }
    except Exception as e:
        print(f"Error in Mann-Whitney U test: {e}")
    
    # Test 4: Chi-squared test on predictions (discretized)
    try:
        preds_a = pd.cut(df_a['prediction'], bins=5).astype(str).values
        preds_b = pd.cut(df_b['prediction'], bins=5).astype(str).values
        contingency_table = pd.crosstab(
            pd.Series(list(preds_a) + list(preds_b)),
            pd.Series(['A']*len(preds_a) + ['B']*len(preds_b))
        )
        chi2, p_val, dof, expected = stats.chi2_contingency(contingency_table)
        tests_results['prediction_chi2'] = {
            "test_name": "Chi-Squared Test (Discretized Predictions)",
            "chi2_statistic": float(chi2),
            "p_value": float(p_val),
            "dof": int(dof),
            "significant": float(p_val) < 0.05,
            "interpretation": "Significant difference in prediction distributions" if p_val < 0.05 else "No significant difference in prediction distributions"
        }
    except Exception as e:
        print(f"Error in chi-squared test: {e}")
    
    # Test 5: Effect size (Cohen's d)
    try:
        mean_a = df_a['latency_ms'].mean()
        mean_b = df_b['latency_ms'].mean()
        std_a = df_a['latency_ms'].std()
        std_b = df_b['latency_ms'].std()
        n_a = len(df_a)
        n_b = len(df_b)
        
        pooled_std = np.sqrt(((n_a - 1) * std_a**2 + (n_b - 1) * std_b**2) / (n_a + n_b - 2))
        cohens_d = (mean_b - mean_a) / pooled_std if pooled_std > 0 else 0
        
        effect_size = "small" if abs(cohens_d) < 0.5 else "medium" if abs(cohens_d) < 0.8 else "large"
        
        tests_results['cohens_d'] = {
            "test_name": "Cohen's d Effect Size (Latency)",
            "cohens_d": float(cohens_d),
            "effect_size": effect_size
        }
    except Exception as e:
        print(f"Error in Cohen's d calculation: {e}")
    
    return tests_results

def generate_recommendation(metrics, tests):
    """Generate recommendation based on analysis results."""
    model_a = metrics.get('model_A', {})
    model_b = metrics.get('model_B', {})
    
    recommendation = {
        "winner": None,
        "reasoning": [],
        "confidence": 0.0
    }
    
    # Check sample sizes
    n_a = model_a.get('count', 0)
    n_b = model_b.get('count', 0)
    
    if n_a == 0 or n_b == 0:
        recommendation["reasoning"].append("Insufficient data for recommendation")
        return recommendation
    
    # Analyze latency
    if 'latency_ttest' in tests:
        latency_test = tests['latency_ttest']
        if latency_test['significant']:
            recommendation["reasoning"].append(
                f"Model B has {'lower' if model_b['mean_latency_ms'] < model_a['mean_latency_ms'] else 'higher'} "
                f"latency (p={latency_test['p_value']:.4f})"
            )
            if model_b['mean_latency_ms'] < model_a['mean_latency_ms']:
                recommendation["winner"] = "B"
                recommendation["confidence"] += 0.3
            else:
                recommendation["winner"] = "A"
                recommendation["confidence"] += 0.3
    
    # Analyze predictions
    if 'prediction_ttest' in tests:
        pred_test = tests['prediction_ttest']
        if pred_test['significant']:
            recommendation["reasoning"].append(
                f"Models show significantly different predictions (p={pred_test['p_value']:.4f}). "
                f"Model B mean: {model_b['mean_prediction']:.4f}, Model A mean: {model_a['mean_prediction']:.4f}"
            )
    
    # Check sample balance
    min_n = min(n_a, n_b)
    max_n = max(n_a, n_b)
    balance = min_n / max_n if max_n > 0 else 0
    
    if balance > 0.8:
        recommendation["reasoning"].append(f"Good sample balance (A:{n_a}, B:{n_b})")
        recommendation["confidence"] += 0.2
    else:
        recommendation["reasoning"].append(f"Imbalanced samples (A:{n_a}, B:{n_b}) - recommend more data")
    
    if not recommendation["winner"]:
        recommendation["reasoning"].append("No statistically significant differences detected - models perform similarly")
        recommendation["winner"] = "Inconclusive - Deploy either variant"
    
    return recommendation

def run_analysis():
    """Run complete A/B test analysis."""
    print("\n" + "="*80)
    print("A/B TEST ANALYSIS REPORT")
    print("="*80 + "\n")
    
    # Load data
    print("Loading prediction data...")
    df = load_predictions()
    
    if len(df) == 0:
        print("ERROR: No prediction data found in database!")
        return
    
    print(f"Total predictions: {len(df)}")
    print(f"Models tested: {', '.join(df['model_variant'].unique())}\n")
    
    # Compute metrics
    print("-" * 80)
    print("PERFORMANCE METRICS")
    print("-" * 80 + "\n")
    
    metrics = compute_metrics(df)
    
    for model_name, model_metrics in metrics.items():
        print(f"\n{model_name.upper()}")
        print("-" * 40)
        for key, value in model_metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")
    
    # Statistical tests
    print("\n\n" + "-" * 80)
    print("STATISTICAL SIGNIFICANCE TESTS")
    print("-" * 80 + "\n")
    
    tests = perform_statistical_tests(df)
    
    for test_name, test_results in tests.items():
        print(f"\n{test_results.get('test_name', test_name)}")
        print("-" * 40)
        for key, value in test_results.items():
            if key != 'test_name':
                print(f"  {key}: {value}")
    
    # Recommendation
    print("\n\n" + "-" * 80)
    print("RECOMMENDATION")
    print("-" * 80 + "\n")
    
    recommendation = generate_recommendation(metrics, tests)
    print(f"Recommended Model: {recommendation['winner']}")
    print(f"Confidence: {recommendation['confidence']*100:.1f}%")
    print("\nReasoning:")
    for i, reason in enumerate(recommendation['reasoning'], 1):
        print(f"  {i}. {reason}")
    
    # Save results to JSON
    results_file = "/app/analysis/results.json"
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    
    results = {
        "timestamp": datetime.utcnow().isoformat(),
        "summary": {
            "total_predictions": len(df),
            "model_a_count": len(df[df['model_variant'] == 'A']),
            "model_b_count": len(df[df['model_variant'] == 'B'])
        },
        "metrics": metrics,
        "statistical_tests": tests,
        "recommendation": recommendation
    }
    
    with open(results_file, "w") as f:
        json.dump(results, f, indent=4)
    
    print(f"\n\nResults saved to {results_file}")
    print("\n" + "="*80 + "\n")
    
    return results

if __name__ == "__main__":
    run_analysis()
