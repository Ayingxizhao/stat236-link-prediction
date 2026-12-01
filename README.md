# STAT 236: Link Prediction Under Missing Edges

This project asks whether **which friendships are hidden** changes how well link-prediction methods perform, even when the same number of friendships is removed. It uses synthetic networks only.

## Current milestone: one simulated school

The generator creates 500 students in four classes. Students are more likely to connect with classmates. The default network targets 12 friends per student and allocates 70% of the expected friendships to within-class pairs. No friendships have been hidden yet.

## Reproduce the example

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run from the repository root:

```bash
uv run scripts/generate_school.py
```

The command uses seed `42` and writes:

- [`data/example_school/students.csv`](data/example_school/students.csv): student IDs, class IDs, and simulated social weights.
- [`data/example_school/friendships.csv`](data/example_school/friendships.csv): one row per friendship, with the two student IDs.

Both files contain generated data, not records about real people.
