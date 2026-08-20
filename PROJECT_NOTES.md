# Project cleanup notes

## Changes made for the GitHub version

- Removed machine-specific dataset paths from reusable source code.
- Converted the main model into importable Python modules.
- Converted the validation-set parsing into a reusable dataset class.
- Added a reusable training entry point and evaluation entry point.
- Added explicit Top-1, Top-5 and Macro F1 metric helpers.
- Preserved the original notebooks as historical experiment records.
- Kept Ray Tune separate from the normal installation because it is optional and computationally expensive.
- Added `.gitignore` rules for datasets, checkpoints, environments and experiment artifacts.
- Added configuration files describing the main experiment settings.

## Important scientific/reproducibility choice

The repository should not silently rewrite the historical experiment and then present new results as if they were the original results. The reported metrics in the README are therefore explicitly labeled as historical results from the academic report. Re-run the refactored code before publishing any new benchmark claims.

## One code-level improvement

The original model calculated the fully connected input size from a fixed 64x64 assumption. The cleaned model infers the actual flattened size by running a dummy 64x64 tensor through the configured block/pooling stack. This preserves the original max-pooling design while removing a brittle hard-coded `in_channels * 8 * 8` expression.

The original Efficient-SE model already used adaptive global pooling, so that architecture is preserved directly.

## Intentionally not included

- Tiny ImageNet dataset
- Model checkpoints
- Local absolute paths
- Temporary training logs
- `.ipynb_checkpoints`
- IDE configuration
