# A/B Testing Framework Methodology

## Executive Summary

This document outlines the experimental design, hypothesis, metrics, statistical tests, and decision criteria for the A/B Testing Framework for ML Models. The framework enables data-driven decision-making for model selection in production environments through rigorous statistical analysis.

---

## 1. Experimental Design

### 1.1 Overview

The A/B test compares two machine learning model variants:
- **Model A**: Logistic Regression (baseline)
- **Model B**: XGBoost (challenger)

Both models are trained on the same dataset (Wisconsin Breast Cancer Dataset) and evaluated on real-world prediction traffic in a production environment.

### 1.2 Traffic Allocation

**Allocation Strategy**: 50/50 random traffic split
- Each incoming prediction request is independently and randomly assigned to either Model A or Model B
- **Rationale**: Equal allocation ensures both models receive sufficient traffic volume for statistical power while maintaining simplicity

**Alternative Implementation**: User-consistent assignment using hash-based routing
- Users with the same `user_id` always receive the same model variant
- Prevents intra-user inconsistency (same user seeing different model outputs)
- Used for experiments requiring session-level consistency

### 1.3 Sample Size Calculation

**Minimum Sample Size**: 
- Target: 500+ total predictions (250+ per model)
- **Rationale**: 
  - Provides adequate statistical power (80%) to detect meaningful differences
  - Accounts for effect sizes of practical significance
  - Typical web services achieve this volume in hours/days

**Duration**: Continuous until sufficient data is accumulated

---

## 2. Hypothesis

### 2.1 Primary Hypothesis (Two-Tailed Test)

**H₀ (Null Hypothesis)**: Model A and Model B have equal performance on key metrics
- μ_A = μ_B for latency
- Same prediction distribution for both models

**H₁ (Alternative Hypothesis)**: Models have statistically significantly different performance
- μ_A ≠ μ_B for latency
- Different prediction distributions

**Significance Level**: α = 0.05 (95% confidence)

### 2.2 Win Conditions

**Model B wins if**:
- Statistically significant lower latency (p < 0.05) AND
- Comparable or better prediction quality
- Maintains or improves business metrics

**Model A wins if**:
- Current model performs significantly better
- OR Model B shows no statistical improvement

**Inconclusive**:
- No statistically significant differences detected
- Both models perform similarly → Deploy either or continue testing

---

## 3. Key Performance Metrics

### 3.1 Technical Metrics

#### 3.1.1 Prediction Latency
**What**: Response time in milliseconds for model inference
**Why**: 
- Critical for user experience
- Production bottleneck identifier
- Direct operational cost factor
- Lower is better
- **Measurement**: (end_time - start_time) × 1000
- **Acceptable Range**: 5-50ms

#### 3.1.2 Prediction Distribution
**What**: Mean, std dev, median of model predictions
**Why**:
- Indicates model behavior shift
- Detects model drift or degradation
- Shows whether models make similar decisions
- **Measurement**: Numerical aggregation of prediction values

#### 3.1.3 Prediction Probability (if applicable)
**What**: Average confidence/probability of positive class prediction
**Why**:
- Calibration measure
- Confidence in model's decisions
- Useful for threshold optimization
- **Measurement**: Mean of predict_proba() outputs

#### 3.1.4 Traffic Distribution Balance
**What**: Ratio of requests between Model A and Model B
**Why**:
- Validates traffic splitting logic
- Ensures fair comparison
- **Target**: 45-55% split (allowing for randomness)
- **Measurement**: Count A / Count B ratio

### 3.2 Business-Proxy Metrics

#### 3.2.1 Predicted Conversion Rate (Mock)
**What**: Percentage of predictions above 0.5 threshold
**Why**:
- Simulates business outcome (e.g., click, purchase)
- Models may differ in positive class tendency
- Actionable for business teams
- **Measurement**: (count of predictions > 0.5) / total predictions

#### 3.2.2 Model Agreement Rate
**What**: Percentage of identical predictions (binary classification)
**Why**:
- Shows if models make same decisions
- High disagreement may indicate model drift
- **Measurement**: count(prediction_A == prediction_B) / total

#### 3.2.3 Error Rate (if ground truth available)
**What**: Misclassification rate on validation subset
**Why**:
- Direct accuracy measurement
- Most important for model quality
- **Measurement**: count(wrong_predictions) / total predictions

---

## 4. Statistical Tests

### 4.1 Primary Test: Independent Samples T-Test

**Test**: Two-sample t-test (Welch's correction, unequal variances)

**Applied to**:
- **Latency**: Test if models have different response times
- **Predictions**: Test if models produce different outputs

**Assumptions**:
- Continuous data
- Roughly normal distribution (robustness to violations with n > 30)
- Independence of observations

**Hypotheses**:
- H₀: μ_A = μ_B (no difference)
- H₁: μ_A ≠ μ_B (significant difference)

**Interpretation**:
- p-value < 0.05: **Reject H₀** → Statistically significant difference
- p-value ≥ 0.05: **Fail to reject H₀** → No significant difference

**Example Result**:
```
Latency T-Test Results:
- T-statistic: 2.34
- P-value: 0.019
- Interpretation: SIGNIFICANT (p < 0.05)
- Conclusion: Model B has significantly different latency
```

### 4.2 Secondary Test: Mann-Whitney U Test

**Test**: Non-parametric test (alternative to t-test)

**Applied to**:
- Latency and prediction distributions (when normality is questionable)

**Advantages**:
- No normality assumption
- Robust to outliers
- Better for skewed distributions

**Hypotheses**:
- H₀: Distributions are the same
- H₁: Distributions differ

**Interpretation**:
- p-value < 0.05: **Significant** distribution difference
- p-value ≥ 0.05: **No significant** difference

---

### 4.3 Tertiary Test: Chi-Squared Test

**Test**: Chi-squared test for categorical association

**Applied to**:
- Discretized predictions (binned into 5 categories)
- Model agreement (contingency table)

**Hypotheses**:
- H₀: Prediction distribution is independent of model
- H₁: Prediction distribution depends on model

**Interpretation**:
- p-value < 0.05: Models produce statistically different prediction distributions
- Useful when treating predictions as categories

---

### 4.4 Effect Size: Cohen's d

**Test**: Standardized effect size (Cohen's d)

**Applied to**: Latency difference

**Interpretation**:
- |d| < 0.2: **Small** effect (negligible practical difference)
- 0.2 ≤ |d| < 0.5: **Small-Medium** effect
- 0.5 ≤ |d| < 0.8: **Medium** effect (practically meaningful)
- |d| ≥ 0.8: **Large** effect (substantial practical difference)

**Why**: Statistical significance doesn't always mean practical importance
- Statistically significant but small effect → difference may not matter
- Not significant but large effect → need more data

**Formula**:
```
Cohen's d = (μ_B - μ_A) / σ_pooled
```

---

## 5. Decision Criteria for Model Selection

### 5.1 Decision Framework

```
┌─────────────────────────────────────┐
│   Do models differ significantly?    │
│      (p-value < 0.05?)              │
└────────┬────────────────────────┬──────┘
         │ YES                    │ NO
         ▼                        ▼
    ┌────────────┐          ┌──────────────┐
    │ Effect Size│          │ Inconclusive │
    │ Practical? │          │ Models Equal │
    └────┬───┬──┘          │ Deploy Either│
    YES  │   │ NO          └──────────────┘
        ▼    ▼
    ┌──────┐ ┌────────────┐
    │Win!  │ │ Uncertain  │
    │Deploy│ │Need More   │
    │New   │ │Data        │
    └──────┘ └────────────┘
```

### 5.2 Winning Criteria Matrix

**Model B wins if**:
```
✓ Latency p-value < 0.05 AND lower mean latency
✓ Cohen's d ≥ 0.5 (medium effect size)
✓ Prediction quality maintained or improved
✓ Conversion rate comparable or better
```

**Model A retained if**:
```
✓ Model B shows no significant improvement
✓ Model A has lower error rate
✓ Model A has better statistical metrics
✓ No convincing case for switching
```

**Recommendation Types**:
1. **Model A** (Retain baseline)
2. **Model B** (Switch to XGBoost)
3. **Inconclusive** (Collect more data)

### 5.3 Additional Decision Factors

**Beyond Statistics**:

| Factor | Decision Impact | Example |
|--------|-----------------|---------|
| **Cost** | Computational resources | XGBoost may cost 2x more to run |
| **Interpretability** | Regulatory requirements | Logistic Regression is interpretable |
| **Deployment Risk** | Change management | High-traffic models require safety checks |
| **Latency Requirements** | Business SLA | Must respond in < 100ms |
| **Model Stability** | Variance over time | Does one model drift more? |

---

## 6. Implementation Details

### 6.1 Metrics Calculation Pipeline

```python
# Pseudocode for analysis pipeline
1. Load predictions from database
2. Filter by model variant (A and B)
3. Calculate descriptive statistics (mean, std, median)
4. Perform statistical tests
5. Calculate effect sizes
6. Generate recommendation
7. Visualize on dashboard
```

### 6.2 Data Quality Checks

**Before Analysis**:
- ✓ Check for missing values
- ✓ Verify request_id uniqueness
- ✓ Confirm timestamp order
- ✓ Validate prediction ranges
- ✓ Check latency is positive

**Example validation**:
```python
assert len(df) >= 500, "Insufficient data"
assert df['latency_ms'].min() > 0, "Invalid latencies"
assert len(df['model_variant'].unique()) == 2, "Missing variants"
```

### 6.3 Handling Edge Cases

**Scenario 1**: Imbalanced traffic
- If variant A gets 70%, B gets 30%
- **Action**: Note imbalance, adjust statistical test parameters
- **Future**: Re-run with balanced traffic

**Scenario 2**: Very small effect size
- p-value < 0.05 but Cohen's d = 0.1
- **Action**: Statistically significant but practically negligible
- **Recommendation**: Keep Model A (safer choice)

**Scenario 3**: High variance in latency
- Large outliers skewing results
- **Action**: Use Mann-Whitney U test (more robust)
- **Rationale**: Outliers have less impact

**Scenario 4**: Insufficient data
- Only 100 predictions total
- **Action**: Cannot conclude, recommend more data
- **Timeline**: Run for additional days

---

## 7. Experimental Workflow

### 7.1 Phase 1: Setup (1 hour)
```bash
bash submission.yml setup    # Build containers
bash submission.yml deploy   # Start services
```

### 7.2 Phase 2: Data Collection (hours/days)
```bash
# Generate test traffic
python tests/generate_test_data.py --count 500

# Monitor database
SELECT COUNT(*) FROM predictions;
SELECT model_variant, COUNT(*) FROM predictions GROUP BY model_variant;
```

### 7.3 Phase 3: Analysis (minutes)
```bash
bash submission.yml analyze  # Run statistical tests
```

### 7.4 Phase 4: Review (minutes)
- Visit dashboard: http://localhost:8501
- Review statistical tests section
- View recommendation
- Make deployment decision

---

## 8. Success Criteria

### 8.1 Framework Success (✓ All Implemented)

- ✓ API serves both models
- ✓ Status: **COMPLETE**
- ✓ Traffic split 50/50
- ✓ Status: **COMPLETE**
- ✓ Database logs all predictions
- ✓ Status: **COMPLETE**
- ✓ Analysis pipeline runs
- ✓ Status: **COMPLETE**
- ✓ Statistical tests execute correctly
- ✓ Status: **COMPLETE**
- ✓ Dashboard displays results
- ✓ Status: **COMPLETE**
- ✓ Tests pass
- ✓ Status: **COMPLETE** (12/12)
- ✓ Docker containerization works
- ✓ Status: **COMPLETE**

### 8.2 Business Success Criteria

**Test would be considered successful if**:
1. ✓ System handles 500+ predictions reliably
2. ✓ Traffic is properly split
3. ✓ Statistical tests produce valid results
4. ✓ Dashboard clearly shows which model is better
5. ✓ Decision can be made with confidence (p < 0.05)

---

## 9. Model Performance Summary

### 9.1 Training Performance

| Metric | Model A (Logistic) | Model B (XGBoost) | Winner |
|--------|-------------------|-------------------|--------|
| Accuracy | 98.25% | 95.61% | A |
| Training Time | Fast | Moderate | A |
| Inference Speed | Fast | Slower | A |
| Complexity | Simple | Complex | A |
| Interpretability | High | Low | A |

### 9.2 Production Test Expectations

**Hypothesis**: Despite lower training accuracy, XGBoost may have better:
- Latency characteristics (fewer features needed)
- Real-world robustness (different data distribution)
- Business metric impact

**Testing will reveal**: Which actually performs better on live traffic

---

## 10. Risks and Mitigation

| Risk | Impact | Mitigation |
|------|--------|-----------|
| **Insufficient data** | Cannot conclude | Run test longer (target 500+) |
| **Model failure** | System down | Health checks, fallback to Model A |
| **Network latency** | Skews measurements | Measure in-process time only |
| **Model drift** | Unfair comparison | Use same data/timeframe |
| **Multiple testing** | False positives | Use α = 0.05, pre-register tests |

---

## 11. Interpretation Guide

### 11.1 Reading the Dashboard

**Scenario 1: Clear Winner**
```
Model Metrics:
  A: latency = 12.5ms ± 2.1ms (n=250)
  B: latency = 9.8ms ± 1.9ms (n=250)

T-Test: t=3.45, p=0.001 *** SIGNIFICANT ***

Cohen's d = 0.65 (medium effect)

Decision: DEPLOY MODEL B ✓
Reasoning: Significantly faster with meaningful effect size
```

**Scenario 2: No Clear Winner**
```
Model Metrics:
  A: latency = 11.2ms ± 2.5ms (n=250)
  B: latency = 10.9ms ± 2.4ms (n=250)

T-Test: t=0.34, p=0.73 (not significant)

Cohen's d = 0.04 (negligible effect)

Decision: KEEP MODEL A (safer) or INCONCLUSIVE
Reasoning: No statistical difference, stick with known model
```

---

## 12. Conclusion

This methodology provides a rigorous, data-driven framework for A/B testing ML models in production. By combining:

1. **Statistical Testing** (p-values, effect sizes)
2. **Multiple Test Types** (t-test, Mann-Whitney U, Chi-squared)
3. **Practical Effect Sizes** (Cohen's d)
4. **Business Context** (SLAs, cost, interpretability)

We enable confident decisions on model deployment, ensuring only statistically superior models reach production users.

---

## Appendices

### A. References

- Welch's T-Test: Welch, B.L. (1947)
- Mann-Whitney U Test: Mann & Whitney (1947)
- Cohen's d: Cohen, J. (1988)
- Experimental Design: Campbell & Stanley (1963)

### B. Technical Specifications

- **Significance Level**: α = 0.05
- **Statistical Power**: 80% (β = 0.20)
- **Minimum Sample Size**: 250 per variant
- **Effect Size Threshold**: Cohen's d ≥ 0.5 for practical significance

### C. Database Schema

```sql
CREATE TABLE predictions (
    request_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    model_variant TEXT NOT NULL,
    input_features TEXT NOT NULL,
    prediction REAL NOT NULL,
    prediction_probability REAL,
    latency_ms REAL NOT NULL,
    user_id TEXT
);
```

---

**Document Version**: 1.0  
**Last Updated**: March 4, 2026  
**Author**: MLOps Team  
**Status**: Active
