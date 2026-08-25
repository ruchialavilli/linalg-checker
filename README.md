# Linalg Checker

A small Mac app for checking linear algebra done by hand. Type matrices into a grid, pick an operation, and see the result next to the NumPy code that computes it.

- 28 operations: addition, products, transpose, determinant, inverse, trace, norms, projections, reflections, rotations and more
- REF and RREF by Gaussian elimination
- Solves Ax = b and says whether there is no solution, exactly one, or infinitely many (with the general solution)
- Optional exact square roots instead of decimals

## Run it

```sh
cd linalg_checker
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run.py
```

## Build the Mac app

```sh
cd linalg_checker
.venv/bin/pip install pyinstaller
packaging/build.sh
```

## Test

```sh
cd linalg_checker
.venv/bin/pip install pytest
.venv/bin/python -m pytest
```

## Scripts

`main.py` and `rref.py` are the original command-line helpers the app is built on. Edit the values at the bottom of each file and run it with `python3`.
