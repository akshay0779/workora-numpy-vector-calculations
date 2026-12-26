# [Day 1] NumPy Vector Calculations — Workora AI Internship (Task 2)

This repository completes **Day 1 · Task 2: NumPy Vector Calculations** for the Artificial Intelligence track. It implements and tests vector dot products, linear algebra transformations, and multi-dimensional NumPy array/tensor operations.

## Project Structure
- `src/vector_ops.py` — Reusable NumPy functions for dot products, norms, cosine similarity, vector projections, 2D linear transformations, linear system solving, eigenvalues/determinants, feature standardization via broadcasting, pairwise distances, and batched 3D tensor multiplication.
- `scripts/run_calculations.py` — Executable script running worked examples and assertions across all categories.
- `notebooks/01_numpy_vector_calculations.ipynb` — Interactive Jupyter Lab notebook with step-by-step calculations and verification checks.
- `tests/test_vector_ops.py` — `unittest` suite validating mathematical identities, tensor shapes, and edge-case error handling.
- `environment.yml` & `requirements.txt` — Environment dependencies (`numpy`, `jupyterlab`, `ipykernel`).

---

## How to Run It

### Option A: Using Conda (Recommended)
```bash
git clone https://github.com/akshay0779/workora-numpy-vector-calculations.git
cd workora-numpy-vector-calculations

conda env create -f environment.yml
conda activate numpy-vectors-env
```

### Option B: Using `pip`
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Run the Calculations Script & Unit Tests
```bash
python scripts/run_calculations.py
python -m unittest discover -s tests -v
```

### Run in Jupyter Lab
```bash
jupyter lab notebooks/01_numpy_vector_calculations.ipynb
```
