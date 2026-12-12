"""Recognize assignment-simplex rows in saved GAP LPs using the matrix alone."""

import argparse
import csv
from pathlib import Path

import highspy
import numpy as np
from scipy.sparse import csc_matrix


def inspect(path):
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    if solver.readModel(str(path)) != highspy.HighsStatus.kOk:
        raise RuntimeError(f"Cannot read {path}")
    lp = solver.getLp()
    matrix = csc_matrix((lp.a_matrix_.value_, lp.a_matrix_.index_, lp.a_matrix_.start_),
                        shape=(lp.num_row_, lp.num_col_)).tocsr()
    starts = matrix.indptr
    col_lower = np.asarray(lp.col_lower_)
    row_lower, row_upper = np.asarray(lp.row_lower_), np.asarray(lp.row_upper_)
    assignment = np.full(lp.num_col_, -1, dtype=int)
    simplex_rows = set()
    for row in np.flatnonzero((row_lower == 1) & (row_upper == 1)):
        segment = slice(starts[row], starts[row + 1])
        columns = matrix.indices[segment]
        if (not len(columns) or not np.all(matrix.data[segment] == 1)
                or not np.all(col_lower[columns] == 0)):
            continue
        if np.any(assignment[columns] >= 0):
            raise ValueError(f"Overlapping simplex rows in {path}")
        assignment[columns] = row
        simplex_rows.add(int(row))
    remaining = set(range(lp.num_row_)) - simplex_rows
    coupling_rows = sum(
        len(set(assignment[matrix.indices[starts[row]:starts[row + 1]]]) - {-1}) > 1
        for row in remaining
    )
    return dict(case=path.parent.name, formulation=path.stem, rows=lp.num_row_,
                columns=lp.num_col_, simplex_rows=len(simplex_rows), coupling_rows=coupling_rows,
                covered_columns=int(np.count_nonzero(assignment >= 0)),
                passed=(np.all(assignment >= 0) and coupling_rows == len(remaining)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [inspect(path) for path in sorted(args.directory.glob("*/*.mps"))]
    if not rows:
        raise ValueError("No saved MPS files")
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not all(row["passed"] for row in rows):
        raise SystemExit("At least one GAP model failed structural validation")
