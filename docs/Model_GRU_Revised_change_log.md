 # Model_GRU_Revised Change Log
 
 Date: 2026-01-30
 File: `Model_GRU_Revised.ipynb`
 
 ## Why this doc exists
 Track mistakes found in the GRU notebook and how they were fixed, so it is easy to explain to the group and avoid repeating them.
 
 ## Key mistakes and fixes
 
 1) Cells executed out of order caused `NameError`
 - Symptom: `X_train` and `batch_X` were not defined in sanity check / prediction cells.
 - Fix: Added safe guards so those cells print a reminder instead of crashing if the data build cell was not run yet.
 - Result: Notebook runs cleanly even if someone clicks a later cell first.
 
 2) Target column was accidentally scaled
 - Symptom: Losses looked nearly flat because the target was standardized.
 - Root cause: `target_col` was also in `feature_cols`, so the scaler modified the target column.
 - Fix: Preserve a raw target column before scaling features, then build sequences from the raw target.
 - Result: Loss/MAE/RMSE are now on the real return scale.
 
 3) Missing test set evaluation
 - Symptom: Only validation metrics were reported.
 - Fix: Added a final `evaluate()` call on the test loader after loading the best model.
 - Result: You now have proper test metrics for the report.
 
 4) Notebook clarity issue
 - Symptom: A stray "try this head" snippet was not valid code.
 - Fix: Converted it into a commented example so the cell is safe to run.
 - Result: Clean execution for demos.
 
 ## What changed (high level)
 - Added guards in sanity and prediction cells.
 - Preserved raw target before feature scaling; use raw target for labels.
 - Added test set evaluation printout.
 - Added target distribution printouts for sanity checks.
 - Cleaned the optional head snippet into comments.
 
 ## Recommended run order for demos
 1. Imports
 2. Config / Hyperparameters
 3. Data loading + helper functions
 4. Build datasets and loaders
 5. Model definition
 6. Training + validation + test evaluation
 
 ## Notes for the report
 - Mention that features are standardized while the target is not.
 - Include final test MAE/RMSE in results.
 - If comparing models, keep the same data splits and target handling.
