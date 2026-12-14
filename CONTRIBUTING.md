# Contributing

This repository is an alpha research toolkit. Contributions should preserve the distinction between retrospective validation and live risk prediction.

## Before opening a pull request

- Describe the user problem and supported PDE/data assumptions.
- Add or update tests for numerical behavior, input validation, and report schema.
- Keep independent runs/cases as the statistical unit; do not treat grid cells as independent replicates.
- Record added operator evaluations and wall time separately for method comparisons.
- Include a negative-result or failure analysis when a method does not work.
- Do not claim calibration, certification, safety, or generalization without an explicit protocol and evidence.

## Local checks

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The optional PINNacle benchmark requires its own environment. Follow `benchmark/README.md`; do not add the upstream checkout, downloaded datasets, checkpoints, or credentials to Git.

## Data and licensing

Do not commit data unless its source, terms, preprocessing, and train/calibration/test role are documented. The repository license has not been selected; coordinate licensing with the project owner before publishing a contribution.
