<div align="center">

<img src="./assets/banner.svg" width="100%"/>

<br><br>

<img src="./assets/chips.svg" height="52"/>

</div>

## What this is

Three classical models — linear regression, logistic regression, and a decision tree — trained on
the same Melbourne housing data from the [`eda-data-pipeline`](https://github.com/HamzaButt22/eda-data-pipeline)
project, evaluated on the same train/test split, so the comparison is actually fair.

This is Week 4 of the same internship as
[`student-management-system`](https://github.com/HamzaButt22/student-management-system) and
[`eda-data-pipeline`](https://github.com/HamzaButt22/eda-data-pipeline). Same format as both: every
day below is **what I was solving for → what I chose → what I didn't choose, and why not.**

<br>

## Run it

```bash
git clone https://github.com/HamzaButt22/classical-ml-comparison.git
cd classical-ml-comparison
pip install pandas numpy scikit-learn jupyter
jupyter notebook model_comparison.ipynb
```

Place `melb_data.csv` in the same folder as the notebook before running — Day 1's `pd.read_csv()`
uses a relative path, so this runs on any machine, not just the one it was written on.

<br>

<div align="center"><img src="./assets/divider.svg" width="100%"/></div>

## How it grew

```mermaid
flowchart LR
    A["Day 1<br/>linear regression"] --> B["Day 2<br/>logistic regression"]
    B --> C["Day 3<br/>train/test split + eval"]
    C --> D["Day 4<br/>decision tree"]
    D --> E["Day 5<br/>comparison report"]
```

<br>

## Notebook, day by day

| Day | Snapshot | What changed |
|---|---|---|
| 1 | [view code](https://github.com/HamzaButt22/classical-ml-comparison/blob/ae42c84567e86a00feef3a86685cecf409da04e1/model_comparison.ipynb) | linear regression on Price |
| 2 | [view code](https://github.com/HamzaButt22/classical-ml-comparison/blob/55992f5c6d5654b2d122c8ace781bbc8a9da5453/model_comparison.ipynb) | binary target + logistic regression |
| 3 | [view code](https://github.com/HamzaButt22/classical-ml-comparison/blob/103494a09269f51f1e1997d59ea718934e0615b3/model_comparison.ipynb) | train/test split, confusion matrix, classification report |
| 4 | [view code](https://github.com/HamzaButt22/classical-ml-comparison/blob/d9f6aaae43d31e70100c349e5a06e08986901f37/model_comparison.ipynb) | decision tree, same split |
| 5 | [view code](https://github.com/HamzaButt22/classical-ml-comparison/blob/f6c8e510db27ae756b45d3fcbe45cb9c04f23b94/model_comparison.ipynb) | comparison report |

<br>

## The decision log

<details>
<summary><b>Day 1 — Three plain numeric features, kept fixed all week</b></summary>
<br>

**Solving for:** a first regression model predicting house price.

**Decision:**
```python
df = df.dropna(subset=['Rooms', 'Bathroom', 'Landsize'])
X = df[['Rooms', 'Bathroom', 'Landsize']]
y = df['Price']
```

Only three simple numeric columns, and `dropna` scoped to just those three — not the whole
DataFrame. Dropping on the full frame would throw away rows that are perfectly usable for this
model just because some *other*, unused column happened to be missing.

**Why the same three features stay fixed through Day 4 too:** every later model in this notebook
trains on this exact same `X`. That's deliberate, not a missed opportunity to add more features —
if the feature set changed between models, a difference in performance could be the features, not
the model. Keeping it fixed means the only thing that changes day to day is the algorithm, which is
the actual point of a model *comparison*.

**One fix made after the fact:** `read_csv` originally pointed at an absolute local path, which
meant the notebook only ran on the machine it was written on. Switched to a relative path so
cloning this repo and running it actually works — the kind of thing that's easy to miss until
someone else (or a future you, on a different machine) tries to run it.

</details>

<details>
<summary><b>Day 2 — A threshold turns regression into classification, and evaluation waits</b></summary>
<br>

**Solving for:** practicing logistic regression, which needs a binary target, not a continuous
price.

**Decision:**
```python
y_class = (df['Price'] > 1000000).astype(int)
logistic_model.fit(X, y_class)
predictions = logistic_model.predict(X)
```

A fixed price cutoff turns the regression problem from Day 1 into a classification problem. Worth
being able to explain *why 1,000,000* specifically if asked — that's a real modeling decision, not
just a round number, and it's the kind of thing worth writing down at the time rather than
reconstructing later.

**Why there's no evaluation yet:** this fits and predicts on the same data it trained on, which
isn't a real evaluation — a model can look perfect just by memorizing what it already saw. That's
not an oversight here; proper evaluation is Day 3's job, on purpose, once a train/test split
exists to make the check honest.

</details>

<details>
<summary><b>Day 3 — A fixed random seed is what makes Day 4 a fair fight</b></summary>
<br>

**Solving for:** an honest evaluation of the Day 2 model, and comparing metrics.

**Decision:**
```python
X_train, X_test, y_train, y_test = train_test_split(X, y_class, test_size=0.2, random_state=42)
```

**Why `random_state=42` matters more than it looks:** without a fixed seed, every rerun produces a
different train/test split, and a different split means different data underlies each model's
score. Fixing the seed here is what lets the Day 4 decision tree reuse the *identical* split — that's
the difference between "these two models were compared fairly" and "these two models happened to
see different data."

**Why `classification_report`/`confusion_matrix` instead of computing accuracy by hand:** unlike
Week 1's mean/median (simple enough to hand-verify), precision/recall/F1 involve enough moving
parts that going straight to the library's tested implementation is the right call, not a shortcut.

</details>

<details>
<summary><b>Day 4 — Capping tree depth on purpose</b></summary>
<br>

**Solving for:** a second model, non-linear this time, on the same split.

**Decision:**
```python
tree_model = DecisionTreeClassifier(max_depth=5, random_state=42)
tree_model.fit(X_train, y_train)
```

**Why `max_depth=5` instead of leaving it unbounded:** an unconstrained decision tree can keep
splitting until it perfectly memorizes the training data — including its noise — which looks great
on training accuracy and fails on anything new. Capping the depth is a deliberate trade: giving up
some ability to fit the training data exactly, in exchange for a model more likely to generalize.
This is the same bias-variance trade-off Day 1's simple 3-feature linear model made implicitly, made
explicit here as a tunable number.

</details>

<details>
<summary><b>Day 5 — Rewriting the report in plain language</b></summary>
<br>

**Solving for:** turning four days of metrics into a verdict — which model actually wins, and why.

**First pass:** the original write-up leaned on dense, formal-sounding phrasing —
"empirical evaluation matrix," "structural engineering compromise regarding the bias-variance
spectrum" — technically-flavored language that didn't actually match how I'd explain any of this
out loud.

**Decision:** rewrote it in the same plain, first-person voice as every other entry in this log.
The substance didn't change — the Decision Tree still wins, for the same structural reason (the
real relationship isn't linear) — but the test for whether a decision log entry is actually mine is
whether I could say it out loud without the notebook open. The first draft failed that test; this
one is meant to pass it.

</details>

<br>

## What's next

Week 4 of an 8-week AI/ML internship track, following
[`student-management-system`](https://github.com/HamzaButt22/student-management-system) (Weeks
1–2) and [`eda-data-pipeline`](https://github.com/HamzaButt22/eda-data-pipeline) (Week 3). A
full-stack capstone is next; all four will link back to a hub repository once it's built the same
way this one was.