"""
Streamlit Dashboard for A/B Testing Results
Visualizes metrics, statistical tests, and model recommendations.
"""
import streamlit as st
import pandas as pd
import json
import os
import sqlite3
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

st.set_page_config(
    page_title="A/B Testing Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .winner-card {
        background-color: #d4edda;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 5px solid #28a745;
    }
    .warning-card {
        background-color: #fff3cd;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 5px solid #ffc107;
    }
    </style>
""", unsafe_allow_html=True)

# Configuration
DB_PATH = os.getenv("DATABASE_PATH", "/app/data/ab_test_logs.db")
RESULTS_FILE = "/app/analysis/results.json"

def load_data():
    """Load data from database and analysis results."""
    # Load predictions from database
    if not os.path.exists(DB_PATH):
        st.error(f"Database not found at {DB_PATH}")
        return None, None
    
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("SELECT * FROM predictions", conn)
        conn.close()
    except Exception as e:
        st.error(f"Error loading database: {e}")
        return None, None
    
    # Load analysis results
    results = None
    if os.path.exists(RESULTS_FILE):
        try:
            with open(RESULTS_FILE, "r") as f:
                results = json.load(f)
        except Exception as e:
            st.warning(f"Could not load analysis results: {e}")
    
    return df, results

def display_header():
    """Display dashboard header."""
    col1, col2 = st.columns([3, 1])
    with col1:
        st.title("📊 A/B Testing Dashboard")
        st.markdown("Production ML Model A/B Test Results & Analysis")
    
    with col2:
        st.markdown("### Status")
        st.info("🟢 Active")

def display_summary_metrics(df, results):
    """Display summary metrics."""
    st.header("📈 Summary Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total = len(df)
        st.metric("Total Predictions", f"{total:,}")
    
    with col2:
        model_a_count = len(df[df['model_variant'] == 'A'])
        st.metric("Model A Requests", f"{model_a_count:,}")
    
    with col3:
        model_b_count = len(df[df['model_variant'] == 'B'])
        st.metric("Model B Requests", f"{model_b_count:,}")
    
    with col4:
        if total > 0:
            balance = min(model_a_count, model_b_count) / max(model_a_count, model_b_count) if max(model_a_count, model_b_count) > 0 else 0
            st.metric("Traffic Balance", f"{balance*100:.1f}%")

def display_performance_comparison(df, results):
    """Display performance metrics comparison."""
    st.header("⚡ Performance Comparison")
    
    if results and 'metrics' in results:
        metrics = results['metrics']
        
        col1, col2 = st.columns(2)
        
        # Latency comparison
        with col1:
            st.subheader("Latency (ms)")
            
            latency_data = []
            for variant in ['model_a', 'model_b']:
                if variant in metrics:
                    latency_data.append({
                        'Model': variant.upper().replace('_', ' '),
                        'Mean': metrics[variant]['mean_latency_ms'],
                        'Std': metrics[variant]['std_latency_ms'],
                        'Min': metrics[variant]['min_latency_ms'],
                        'Max': metrics[variant]['max_latency_ms']
                    })
            
            if latency_data:
                df_latency = pd.DataFrame(latency_data)
                
                fig = go.Figure(data=[
                    go.Bar(
                        name='Mean',
                        x=df_latency['Model'],
                        y=df_latency['Mean'],
                        error_y=dict(type='data', array=df_latency['Std']),
                        marker_color=['#0066cc', '#ff6600']
                    )
                ])
                
                fig.update_layout(
                    yaxis_title="Latency (ms)",
                    hovermode='x unified',
                    showlegend=False,
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                with st.expander("Detailed Metrics"):
                    st.dataframe(df_latency, use_container_width=True)
        
        # Prediction distribution
        with col2:
            st.subheader("Prediction Distribution")
            
            pred_data = []
            for variant in ['model_a', 'model_b']:
                if variant in metrics:
                    pred_data.append({
                        'Model': variant.upper().replace('_', ' '),
                        'Mean': metrics[variant]['mean_prediction'],
                        'Std': metrics[variant]['std_prediction'],
                        'Median': metrics[variant]['median_prediction']
                    })
            
            if pred_data:
                df_pred = pd.DataFrame(pred_data)
                
                fig = go.Figure(data=[
                    go.Bar(
                        name='Mean',
                        x=df_pred['Model'],
                        y=df_pred['Mean'],
                        error_y=dict(type='data', array=df_pred['Std']),
                        marker_color=['#0066cc', '#ff6600']
                    )
                ])
                
                fig.update_layout(
                    yaxis_title="Prediction Value",
                    hovermode='x unified',
                    showlegend=False,
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)

def display_statistical_tests(results):
    """Display statistical significance tests."""
    st.header("🔬 Statistical Significance Tests")
    
    if results and 'statistical_tests' in results:
        tests = results['statistical_tests']
        
        if not tests:
            st.info("No statistical tests have been performed yet.")
            return
        
        # Create tabs for each test
        test_tabs = st.tabs([t.get('test_name', name).split(' (')[0] for name, t in tests.items()])
        
        for tab, (test_name, test_results) in zip(test_tabs, tests.items()):
            with tab:
                col1, col2, col3 = st.columns(3)
                
                if 'p_value' in test_results:
                    p_value = test_results['p_value']
                    
                    with col1:
                        significance = "✅ Significant" if p_value < 0.05 else "❌ Not Significant"
                        st.metric("P-Value", f"{p_value:.6f}")
                    
                    with col2:
                        st.metric("Significance Level", "α = 0.05")
                    
                    with col3:
                        st.metric("Result", significance)
                    
                    # Interpretation
                    if 'interpretation' in test_results:
                        if p_value < 0.05:
                            st.success(test_results['interpretation'])
                        else:
                            st.warning(test_results['interpretation'])
                
                # Display all test details
                with st.expander("Detailed Results"):
                    for key, value in test_results.items():
                        if key not in ['test_name', 'interpretation']:
                            if isinstance(value, float):
                                st.write(f"**{key}**: {value:.6f}")
                            else:
                                st.write(f"**{key}**: {value}")

def display_recommendation(results):
    """Display the final recommendation."""
    st.header("🎯 Recommendation")
    
    if results and 'recommendation' in results:
        rec = results['recommendation']
        
        winner = rec.get('winner', 'Inconclusive')
        confidence = rec.get('confidence', 0) * 100
        
        # Display winner
        if 'Inconclusive' in winner:
            st.warning(f"### {winner}")
            st.info("Both models perform similarly. No statistical evidence of superior performance.")
        else:
            st.success(f"### Model {winner} is Recommended")
            st.metric("Confidence", f"{confidence:.1f}%")
        
        # Display reasoning
        st.subheader("Reasoning")
        reasoning = rec.get('reasoning', [])
        if reasoning:
            for i, reason in enumerate(reasoning, 1):
                st.write(f"{i}. {reason}")
        
        # Action items
        st.subheader("Recommended Actions")
        if 'Inconclusive' not in winner:
            st.write(f"""
            - **Deploy Model {winner}** to production
            - Monitor performance metrics in real-time
            - Continue A/B testing to gather more data
            - Set up alerts for performance degradation
            """)
        else:
            st.write("""
            - Collect more data for statistical power
            - Review model architectures and features
            - Consider different traffic split ratios
            - Expand metrics to include business KPIs
            """)
    else:
        st.info("Run analysis to generate recommendation.")

def display_data_explorer(df):
    """Display raw data explorer."""
    st.header("📋 Data Explorer")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        variant_filter = st.multiselect(
            "Filter by Model Variant",
            options=['A', 'B'],
            default=['A', 'B']
        )
    
    with col2:
        limit = st.slider("Display records", 10, 1000, 100)
    
    # Filter data
    filtered_df = df[df['model_variant'].isin(variant_filter)].tail(limit)
    
    # Display summary
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Records shown", len(filtered_df))
    with col2:
        avg_latency = filtered_df['latency_ms'].mean()
        st.metric("Avg Latency (ms)", f"{avg_latency:.2f}")
    with col3:
        models = ', '.join(filtered_df['model_variant'].unique())
        st.metric("Models", models)
    
    # Display table
    st.dataframe(filtered_df, use_container_width=True)

def display_last_updated(results):
    """Display last updated timestamp."""
    if results and 'timestamp' in results:
        st.sidebar.divider()
        st.sidebar.caption(f"Last Updated: {results['timestamp']}")

def main():
    """Main dashboard function."""
    # Load data
    df, results = load_data()
    
    if df is None or len(df) == 0:
        st.error("No prediction data available. Please run the API and make some predictions first.")
        st.info("""
        To get started:
        1. Start the API: `uvicorn api.main:app --reload`
        2. Make predictions: `python tests/generate_test_data.py`
        3. Run analysis: `python analysis/run_analysis.py`
        """)
        return
    
    # Display content
    display_header()
    
    st.divider()
    display_summary_metrics(df, results)
    
    st.divider()
    display_performance_comparison(df, results)
    
    st.divider()
    display_statistical_tests(results)
    
    st.divider()
    display_recommendation(results)
    
    st.divider()
    display_data_explorer(df)
    
    # Sidebar information
    st.sidebar.title("ℹ️ About")
    st.sidebar.info("""
    **A/B Testing Framework**
    
    This dashboard visualizes the results of production A/B tests comparing multiple ML model variants.
    
    **Key Features:**
    - Real-time metrics tracking
    - Statistical significance testing
    - Model performance comparison
    - Data-driven recommendations
    """)
    
    st.sidebar.title("🔄 Refresh")
    if st.sidebar.button("Refresh Data"):
        st.rerun()
    
    display_last_updated(results)

if __name__ == "__main__":
    main()
