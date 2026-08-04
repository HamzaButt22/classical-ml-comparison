# classical-ml-comparison

A predictive machine learning repository exploring classical supervised learning classification and regression algorithms using Scikit-Learn.

## 📅 Project Version History
- **Week 4**
   - [Day 1 Code Version](https://github.com/HamzaButt22/classical-ml-comparison/blob/ae42c84567e86a00feef3a86685cecf409da04e1/model_comparison.ipynb) — Built ordinary least squares Linear Regression pipelines to extract continuous structural weight coefficients.
   - [Day 2 Code Version](https://github.com/HamzaButt22/classical-ml-comparison/blob/55992f5c6d5654b2d122c8ace781bbc8a9da5453/model_comparison.ipynb) — Engineered binary classification label vectors and trained Logistic Regression log-odds models.
   - [Day 3 Code Version](https://github.com/HamzaButt22/classical-ml-comparison/blob/103494a09269f51f1e1997d59ea718934e0615b3/model_comparison.ipynb) — Built cross-validation partitioning routines and compiled standard classification performance metrics.
   - [Day 4 Code Version](https://github.com/HamzaButt22/classical-ml-comparison/blob/d9f6aaae43d31e70100c349e5a06e08986901f37/model_comparison.ipynb) — Trained a non-linear Decision Tree classifier to compare performance metrics against the linear logistic baseline.


---

## Week 4

### Day 1 Milestone
- Initialized local workspace tracking environments for Project #2 (Classical ML Comparison).
- Developed a multivariate Linear Regression pipeline mapping independent spatial features against property market evaluations.
- Extracted explicit structural weight coefficients to mathematically interpret variable impacts.

#### Features Built Day 1
- Read clean data assets dynamically across project repository boundaries via relative path descriptors.
- Configured a protective parsing filter dropping incomplete entries via `.dropna(subset=[])` structures.
- Structured multivariate continuous predictor arrays ($X$) and isolated target dependent arrays ($y$).
- Instantiated and fitted an OLS estimator using Scikit-Learn's `LinearRegression().fit()` mechanics.
- Extracted exact mathematical intercepts and continuous variable slopes via `.intercept_` and `.coef_` tracking attributes.

### Day 2 Milestone
- Engineered a binary classification pipeline to group property records into discrete luxury and standard valuation categories.
- Modeled structural class distributions using a sigmoid log-odds curve across independent continuous predictors.
- Generated sample predictions on data matrices to verify binary classification routing mechanics.

#### Features Built Day 2
- Developed structural threshold target labels ($y_{class}$) using boolean masks and memory type-casting (`.astype(int)`).
- Generated cohort frequency summaries via `.value_counts()` to isolate a balanced split of 7,837 standard and 5,743 premium targets.
- Instantiated and trained an iterative binary classifier using Scikit-Learn's `LogisticRegression(max_iter=1000).fit()`.
- Compiled array prediction vectors using the native `.predict()` extraction method, mapping binary categorical outcomes.

### Day 3 Milestone
- Implemented a rigorous train/test split framework to eliminate data leakage and ensure model generalizability.
- Conducted a comprehensive diagnostic performance evaluation of the Logistic Regression classifier on unseen validation sets.
- Compiled mathematical classification reports measuring the model's structural precision, recall, and decision boundaries.

#### Features Built Day 3
- Partitioned dataset features dynamically into 80% training arrays and 20% isolated validation testing arrays using Scikit-Learn's `train_test_split()`.
- Enforced statistical repeatability across array distributions by anchoring split matrices with a fixed `random_state=42` seed parameter.
- Deployed a data validation pipeline executing `.fit()` strictly on training subsets and extracting predictions via `.predict()` on hidden test rows.
- Generated comprehensive terminal performance audits displaying explicit class Confusion Matrices and multi-variable metric outputs via `classification_report()`.

### Day 4 Milestone
- Developed a non-linear Decision Tree classification pipeline on the identical train/test data partitions.
- Configured architectural regularization boundaries on the tree model to prevent high-variance overfitting.
- Compiled an analytical performance comparison auditing accuracy, precision, and recall vectors across both models.

#### Features Built Day 4
- Instantiated a non-linear tree-based estimator using Scikit-Learn's `DecisionTreeClassifier()`.
- Implemented explicit hyperparameter pruning by enforcing a strict constraint parameter (`max_depth=5`) to limit node splitting depth.
- Fitted the tree logic model on historical training vectors and extracted prediction targets on hidden test subsets via `.predict()`.
- Evaluated non-linear diagnostic scores side-by-side against the initial Day 2 linear baseline via `classification_report()`.