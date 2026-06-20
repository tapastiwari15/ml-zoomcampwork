# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This is a Jupyter notebook project for the [ML Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp) Week 1 homework. It covers exploratory data analysis and linear algebra fundamentals using a car price dataset (`carpricedata.csv`).

## Running the Notebooks

```bash
# Launch Jupyter in the repo directory
jupyter notebook

# Execute a notebook non-interactively and save outputs
jupyter nbconvert --to notebook --execute homework_week1_ml-zoomcamp\(1\).ipynb --output output.ipynb
```

The notebooks require Python with `pandas` (1.2.4) and `numpy` (1.20.1) installed.

## Dataset

The notebooks load data from a hardcoded Windows local path:
```python
df = pd.read_csv('C:\\Users\\Tapas.Tiwari\\Desktop\\Python Notebooks\\ml-zoomcamp\\carpricedata.csv')
```
This path must be updated to point to the local `carpricedata.csv` before running. The dataset is not included in the repository.

## Notebook Versions

There are two notebook files:

- **`homework_week1_ml-zoomcamp.ipynb`** — original submission. Contains a shape-mismatch bug in the final linear regression cell: `y.dot(w1)` fails because `w1` is `(3, 31)` but `y` is `(7,)`.
- **`homework_week1_ml-zoomcamp(1).ipynb`** — corrected version. Fixes the bug by dropping duplicates from the Rolls-Royce subset before matrix construction and using the correct normal equation order: `XTXInv.dot(X.T).dot(y)`.

## Key Patterns

**Linear regression weights via the normal equation** (used in both notebooks):
```python
# w = (XᵀX)⁻¹ Xᵀ y
XTX = X.T.dot(X)
XTXInv = np.linalg.inv(XTX)
w = XTXInv.dot(X.T).dot(y)
```

**Missing value imputation pattern**:
```python
mean_val = df['Engine HP'].mean()
df.fillna(value={'Engine HP': mean_val})  # returns new df; does not modify in-place
```
