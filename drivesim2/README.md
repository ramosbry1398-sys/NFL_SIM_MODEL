# NFL_SIM_MODEL

DriveSim 2 research code repository.

## Current state

The Step 2 engine has been recovered from the Colab/Drive persistence work and is being moved here so the code can be inspected as normal source rather than reconstructed from notebook execution history.

The current persisted engine artifact is **not yet considered validated**. In particular, its standalone import previously failed because `players_df` is referenced before being defined. That defect is intentionally not hidden.

Next work: inspect the engine as source, repair dependencies/interfaces, run compile/import/unit checks, then resume model creation and validation.

No production/Lovable changes are authorized by this repository.
