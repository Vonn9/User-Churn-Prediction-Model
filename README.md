# 🍼 FATER Churn Prediction
> Predicting user disengagement for a parenting loyalty app using XGBoost — **Test AUC: 0.946**

Built as part of the FATER Grand Challenge | Group 23

---

##  Overview

FATER's loyalty app serves parents tracking their baby's growth and engaging with product missions and rewards. This project builds an end-to-end machine learning pipeline to identify users at risk of disengagement — enabling early, targeted retention interventions before churn becomes irreversible.

**The core question:** Can we predict, from a user's historical behavior, whether they will disengage in the next 90 days?

> ⚠️ The original dataset is proprietary and cannot be shared. All outputs, visualizations, and results are available in [`notebooks/churn_model_fat_final.ipynb`](notebooks/churn_model_fat_final.ipynb).

---

##  Project Structure

```
├── notebooks/
│   └── churn_model_fat_final.ipynb   # Full pipeline with outputs
├── presentation/
│   └── Grand_Challenge_FATER.pdf     # Final presentation slides
└── README.md
```

---

##  Methodology

```
Raw Data → Data Preprocessing → Feature Engineering → EDA
    → Feature Selection → Model Training → Threshold Optimization → User Profiling
```

**Step 1 — Data Preprocessing**
- ID bridge construction to unify `idSSO` and `userId` across tables
- Datetime standardization across all event logs

**Step 2 — Feature Engineering**
- Timeline split: Historical window → 7-day buffer → 90-day future window (target)
- Behavioral features: Recency, Frequency, Consistency, Trend
- Rewards features: Mission completion, Points accumulated, Redemption activity
- Demographic features: Baby age, Province, Time-of-day usage

**Step 3 — Feature Selection**
- ANOVA F-test ranking across all candidate features
- Validation AUC evaluated for k = 3 to 16 features
- Performance stabilizes at k = 7–8 → **8 features selected**

| Selected Feature | Description |
|---|---|
| `completion_rate` | Mission completion ratio |
| `total_missions_joined` | Total missions participated |
| `days_since_last_scan` | Recency of last product scan |
| `login_velocity` | Login rate over time |
| `logins_last_30d` | Login count in last 30 days |
| `scan_last_30d` | Scan count in last 30 days |
| `total_points` | Cumulative loyalty points |
| `total_rewards_redeemed` | Total rewards redeemed |

**Step 4 — Modeling**
- Baseline: Logistic Regression
- Final model: XGBoost with Bayesian Optimization (tuning `n_estimators`, `max_depth`, `learning_rate`)

**Step 5 — Threshold Optimization**
- Default threshold: 0.5
- Optimal threshold: 0.366 — derived by maximizing F1 score on the validation set's precision-recall curve

**Step 6 — User Profiling**
- Users segmented into Active / At-risk / Churn based on predicted probability
- Profiles enriched with baby age, province, and device data

---

##  Results

### Model Comparison

| Model | Train AUC | Validation AUC | Test AUC |
|---|---|---|---|
| Logistic Regression | 0.942 | 0.938 | — |
| **XGBoost** | — | **0.954** | **0.946** |

### Threshold Optimization

| Threshold | Precision | Recall |
|---|---|---|
| 0.500 (default) | 0.9167 | 0.8439 |
| **0.366 (optimal)** | **0.8997** | **0.8783** |

### User Segment Profiles

| Feature | Active | At-Risk | Churn |
|---|---|---|---|
| Total Points | 2591.76 | 526.74 | 222.83 |
| Days Since Last Scan | 19.87 | 73.28 | 103.14 |
| Logins Last 30 Days | 12.45 | 1.57 | 0.65 |
| Completion Rate | 0.92 | 0.86 | 0.23 |
| Baby Age (months) | 18.43 | 11.45 | 22.15 |

---

##  Key Findings

- **Churn is an activation problem, not a retention problem.** Most churned users never meaningfully engaged with the platform to begin with — median total points of 0, zero scans in the last 30 days.
- **At-risk users are recoverable.** Despite low login frequency, they retain a completion rate of 0.86 — identical to active users. Their disengagement is driven by declining touch frequency, not loss of intent.
- **The 12-month baby milestone is the critical intervention point.** Engagement begins declining as babies approach this age. Intervening proactively at this milestone outperforms reactive re-engagement.
- **`days_since_last_scan` is the single strongest predictor.** The 28-day inactivity threshold can be operationalized directly as an automated re-engagement trigger.
- **Geographic variation is significant.** Palermo and Caserta show the highest churn rates among large-user-base provinces and are the highest-priority targets for regional campaigns.

---

##  Retention Strategy

**Who to target:** At-risk users with baby age ≤ 17 months, last scan > 28 days ago, logins < 3 in past 30 days, total points < 660

**When:**
- Proactive — baby reaching 12 months
- Reactive — scan inactivity ≥ 28 days, or logins ≤ 3 in past 30 days

**How:**
1. Push simple, low-effort missions to re-establish engagement habit
2. Send rewards redemption notifications (most at-risk users have never redeemed)
3. Deliver baby milestone-triggered personalized content
4. Design regional campaigns for high-churn provinces

---

## ⚙️ Requirements

```bash
pip install xgboost scikit-learn pandas numpy matplotlib seaborn ydata-profiling bayesian-optimization
```

---

## Author

- Yunbo Feng 冯云博（Vonn）
