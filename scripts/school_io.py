"""Read validated school CSVs and write CSV results."""

import csv
from pathlib import Path


Friendship = tuple[int, int]


def read_school(school: Path) -> tuple[list[int], list[Friendship]]:
    with (school / "students.csv").open(newline="", encoding="utf-8") as file:
        students = [int(row["student_id"]) for row in csv.DictReader(file)]
    roster = set(students)
    if len(roster) != len(students):
        raise ValueError("The student list contains duplicate IDs.")

    friendships = []
    seen = set()
    with (school / "friendships.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            a, b = sorted((int(row["student_a"]), int(row["student_b"])))
            if a == b or a not in roster or b not in roster:
                raise ValueError(f"Invalid friendship: {(a, b)}")
            if (a, b) in seen:
                raise ValueError(f"Duplicate friendship: {(a, b)}")
            seen.add((a, b))
            friendships.append((a, b))
    return students, friendships


def write_csv(path: Path, header, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
