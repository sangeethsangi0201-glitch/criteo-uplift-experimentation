# Ad-Tech Conversion & Uplift Experimentation Analysis

## Executive Summary
Using randomized A/B test data from the **Criteo Uplift dataset** (~1.40M randomly sampled users from 13.98M ad-exposure logs), this project validates experiment integrity and optimizes ad-targeting ROI using causal uplift modeling.

* **Experiment Integrity:** Passed Sample Ratio Mismatch (SRM) validation (`p = 0.2617`, 85.03% Treatment vs. 14.97% Control).
* **Baseline Impact:** Ad exposure drove a **+62.68% relative lift** in conversion (`0.1964%` Control vs. `0.3196%` Treatment, `p = 3.40e-29`).
* **Model Optimization:** A two-model LightGBM **T-Learner** achieved a **+0.810% conversion lift** in the top user decile (**6.6x higher** than the `+0.1231%` overall baseline), capturing nearly all incremental conversions within the **top 30% targeted segment** and cutting projected ad-spend waste by **70%**.

## Key Visualization
![Qini Curve](qini_curve.png)

### Live Interactive Uplift & ROI Simulator
[![Live Streamlit App](https://shields.io🚀_Live_App-Streamlit_Cloud-FF4B4B?style=for-the-badge)](https://criteo-uplift-experimentation-hbzhectt9a8jqszqur5t85.streamlit.app
)

![Executive Uplift KPIs](criteo_uplift_dashboard_overview1.png.png)
![Uplift Segmentation & Qini Curve](criteo_uplift_dashboard_overview2.png.png)
![Net Incremental Profit Curve](criteo_roi_profit_curve.png)
![ROI Decile Table](criteo_roi_decile_table.png)
![Scored Persuadable Cohort](criteo_scored_cohort.png)


## Uplift Performance by Targeted Decile

| Segment | Users | Control Conv % | Treatment Conv % | Actual Lift % |
| :--- | :---: | :---: | :---: | :---: |
| **Top 10%** | 41,939 | 1.257% | 2.067% | **+0.810%** |
| **Top 20%** | 41,939 | 0.143% | 0.137% | -0.006% |
| **Top 30%** | 42,739 | 0.047% | 0.066% | +0.020% |
| **Top 40%** | 41,139 | 0.048% | 0.034% | -0.013% |
| **Top 50%** | 42,078 | 0.000% | 0.022% | +0.022% |
| **Bottom 50% (60–100%)** | ~209,554 | — | — | Near-zero / Negative |

## Tech Stack & Methodology
* **Experiment Validation:** Chi-Square SRM test, Welch's t-test (`SciPy`, `SQL`)
* **Causal Uplift Modeling:** Two-Model T-Learner (`LightGBM`, `Scikit-Learn`)
* **Evaluation:** Cumulative Incremental Conversions (Qini Curve) & Decile Lift Analysis
