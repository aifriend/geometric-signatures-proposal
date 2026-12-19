# Withdrawn figures and results

These files were withdrawn in December 2026. They stay here so that anyone can check what went wrong, and they are not valid evidence.

- **Invalid values.** In `comparisons.json`, 14 of the 124 comparisons have no valid effect (`NaN`, "not a number") but still carry a p-value of about 0.001.
- **Wrong counts.** Figures 1, 2, 4 and 6 include those 14 comparisons.
- **No correction.** Neither the file nor the figures correct for making many comparisons at once.
- **The script has the same problem.** `scripts/visualize_phase2.py` made these figures and still counts the invalid comparisons. It needs the original run files, which are not published here.

The [main page](../../README.md) explains why the project was closed.
