# 🍼 FATER Churn Prediction
> Predicting user disengagement for a parenting loyalty app using XGBoost — **Test AUC: 0.946**

Built as part of the FATER Grand Challenge | Group 23

---

## 📌 Overview

FATER's loyalty app serves parents tracking their baby's growth and engaging with product missions and rewards. This project builds an end-to-end machine learning pipeline to identify users at risk of disengagement — enabling early, targeted retention interventions before churn becomes irreversible.

**The core question:** Can we predict, from a user's historical behavior, whether they will disengage in the next 90 days?

> ⚠️ The original dataset is proprietary and cannot be shared. All outputs, visualizations, and results are available in [`churn_model_fat_final.ipynb`](churn_model_fat_final.ipynb).

---

## 📁 Project Structure

```
├── churn_model_fat_final.ipynb   # Full pipeline with saved outputs
├── presentation/
│   └── Grand_Challenge_FATER.pdf
└── README.md
```

---

## 🔧 Methodology

```
Step 1: Data Preprocessing
    → Step 2: Feature Engineering
        → Step 3: Exploratory Data Analysis
            → Step 4: Feature Selection
                → Step 5: Modeling & Evaluation
                    → Step 6: User Profiling
```

---

### Step 1 — Data Preprocessing

- **1.1 ID Matching:** Raw data comes from multiple tables using different identifiers (`idSSO` and `userId`). A bridge table is constructed from `rewusers` to unify all downstream joins.
- **1.2 Time Standardization:** All event timestamps converted to a consistent datetime format, with a reference date defined as the anchor point separating historical features from future target labels.

---

### Step 2 — Feature Engineering

**2.1 Timeline-based Split** to prevent data and label leakage:
```
|<------ Historical Window ------->|<-- Buffer (7d) -->|<-- Future Window (90d) -->|
                                   ↑
                            Reference Date T
```

**2.2 Target Variable:** A user is labeled as churned if they have zero logins AND zero scans in the 90-day future window.

**2.3 Feature Construction** from the historical window:

| Category | Features |
|---|---|
| Behavioral | Recency, Frequency, Consistency, Trend |
| Rewards | Mission completion, Points accumulated, Redemption activity |
| Other | Baby age, Province, Time-of-day usage, MomtoMom count |

---

### Step 3 — Exploratory Data Analysis

- **3.1 Dataset Overview:** Total users, logins, scans, mission participation, rewards activity
- **3.2 Churn Distribution:** Significant class imbalance identified — AUC and F1 used as primary metrics
- **3.3 Feature-level Analysis:** Behavioral comparison between active and churned users across all engineered features

---

### Step 4 — Feature Selection

**4.1 Data Split:**

| Split | Size | Purpose |
|---|---|---|
| Training set | 70% | Model fitting |
| Validation set | 15% | Feature selection & hyperparameter tuning |
| Test set | 15% | Final unbiased evaluation |

**4.2 Selection Method:** ANOVA F-test ranking + validation AUC evaluated across k = 3 to 16 features. Performance stabilizes at k = 7–8 → **8 features selected.**

**Selected features (k=8):**

| Feature | Description |
|---|---|
| `completion_rate` | Mission completion ratio |
| `total_missions_joined` | Total missions participated |
| `days_since_last_scan` | Recency of last product scan |
| `login_velocity` | Login rate over time |
| `logins_last_30d` | Login count in last 30 days |
| `scan_last_30d` | Scan count in last 30 days |
| `total_points` | Cumulative loyalty points |
| `total_rewards_redeemed` | Total rewards redeemed |

---

### Step 5 — Modeling and Evaluation

**5.1 Logistic Regression (Baseline)**

| Split | AUC |
|---|---|
| Train | 0.9419 |
| Validation | 0.9381 |

**5.2 XGBoost (Final Model)**

Hyperparameters tuned via Bayesian Optimization (`n_estimators`, `max_depth`, `learning_rate`):

| Split | AUC |
|---|---|
| Validation | 0.9536 |
| **Test** | **0.9460** |

**5.3 Model Comparison**

| Model | Validation AUC | Test AUC |
|---|---|---|
| Logistic Regression | 0.9381 | — |
| **XGBoost** | **0.9536** | **0.9460** |

**5.4 Threshold Optimization** — optimal threshold derived by maximizing F1 on the validation precision-recall curve:

| Threshold | Precision | Recall |
|---|---|---|
| 0.500 (default) | 0.9167 | 0.8439 |
| **0.366 (optimal)** | **0.8997** | **0.8783** |

**5.5 Error Analysis:** 46 active users misclassified as churned (False Negatives) — likely low-frequency users whose natural engagement cadence is slower than the population average.

---

### Step 6 — User Profiling

**6.1 User Segmentation** based on predicted churn probability:

| Segment | Probability Range | Interpretation |
|---|---|---|
| Active | ≥ 0.70 | High confidence of continued engagement |
| At-risk | 0.366 – 0.699 | Borderline users with recoverable potential |
| Churn | < 0.366 | High confidence of disengagement |

**6.2 Segment Profiles:**

| Feature | Active | At-Risk | Churn |
|---|---|---|---|
| Total Points | 2591.76 | 526.74 | 222.83 |
| Days Since Last Scan | 19.87 | 73.28 | 103.14 |
| Logins Last 30 Days | 12.45 | 1.57 | 0.65 |
| Completion Rate | 0.92 | 0.86 | 0.23 |
| Baby Age (months) | 18.43 | 11.45 | 22.15 |

**6.3 Geographic Analysis:** Churn rates mapped across Italian provinces. Highest-priority regions by churn rate × user base size: Palermo, Caserta, Firenze.

---

## 💡 Key Findings

- **Churn is an activation problem, not a retention problem.** Most churned users never meaningfully engaged — median total points near 0, zero scans in the last 30 days.
- **At-risk users are recoverable.** Completion rate of 0.86 — nearly identical to active users (0.92). Disengagement is driven by declining touch frequency, not loss of intent.
- **The 12-month baby milestone is the critical intervention point.** Engagement begins declining predictably as babies approach this age.
- **`days_since_last_scan` is the strongest predictor.** The 28-day inactivity threshold can be operationalized directly as an automated re-engagement trigger.
- **Geographic variation is significant.** Palermo and Caserta have the highest churn rates among large-user-base provinces.

---

## 🎯 Retention Strategy

**Who:** At-risk users — baby age ≤ 17 months, last scan > 28 days, logins < 3 in past 30 days, total points < 660

**When:**
- Proactive — baby reaching 12 months
- Reactive — scan inactivity ≥ 28 days, or logins ≤ 3 in past 30 days

**How:**
1. Push simple, low-effort missions to re-establish engagement habit
2. Send rewards redemption notifications (most at-risk users have never redeemed)
3. Deliver baby milestone-triggered personalized content
4. Design regional campaigns for high-churn provinces (Palermo, Caserta, Firenze)

---

## ⚙️ Requirements

```bash
pip install xgboost scikit-learn pandas numpy matplotlib seaborn ydata-profiling bayesian-optimization
```

---

## Author

- Yunbo Feng 冯云博（Vonn）
