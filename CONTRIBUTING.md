# Contributing / extending the project

This repository is primarily a portfolio and academic project. If you extend it:

1. Keep dataset paths outside source code.
2. Put reusable model code in `src/models/`.
3. Put training/evaluation logic in `src/` rather than notebook-only cells.
4. Save large checkpoints outside Git.
5. Record important experiment settings and metrics.
