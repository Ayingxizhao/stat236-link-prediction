# STAT 236: Link Prediction Under Missing Edges

This project asks whether **which friendships are hidden** changes how well link-prediction methods perform, even when the same number of friendships is removed. It uses synthetic networks only.

## Simulated schools

The generator creates 500 students in four classes. Students are more likely to connect with classmates. The default network targets 12 friends per student and allocates 70% of the expected friendships to within-class pairs.

## Reproduce the example

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run from the repository root:

```bash
uv run scripts/generate_school.py
```

The command uses seed `42` and writes:

- [`data/example_school/students.csv`](data/example_school/students.csv): student IDs, class IDs, and simulated social weights.
- [`data/example_school/friendships.csv`](data/example_school/friendships.csv): one row per friendship, with the two student IDs.

Both files contain generated data, not records about real people.

## Create a test by hiding friendships

Run any of these commands from the repository root. Each uses the original example school and hides 10% of its friendships by default.

```bash
python3 -m scripts.masks.hide_friendships_random
python3 -m scripts.masks.hide_friendships_hub_focused
python3 -m scripts.masks.hide_friendships_low_degree_focused
```

The hiding scripts live in `scripts/masks/`. Each writes a separate test folder under `data/masks/`, with `observed/` for predictor input and `answer_key.csv` for grading. The original school stays unchanged. To rerun a test without overwriting an existing folder, pass `--output` with a new path.
