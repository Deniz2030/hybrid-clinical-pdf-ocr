# Primary OCR implementation

The inference driver stages the 40 test PDFs and starts separate CPU processes. The two selection JSON files record the frozen regional and full-page settings. The current benchmark is shared by all routes. The saved output verifier uses predictions and labelled references after inference.

The five JSON inventories under `locks/` give installed package versions. The Windows helper reads those inventories. The two historical RapidOCR wheels have independent SHA-256 records. `weights.csv` identifies the 17 assets checked by the wrapper. The original shared libraries and external model files must be acquired through an authorized source.

For archived results, use the repository's top-level replay. For a fresh primary run on a compatible Windows installation with the exact assets already acquired, use these commands from this directory in the prepared study tree. Adjust paths to the local installation.

```powershell
py -3.11 -B setup_cpu_envs.py --weights C:\IJDAR\CPU_MODELS --destination C:\IJDAR\venvs
py -3.11 -B cpu_replay.py infer --venvs C:\IJDAR\venvs --weights C:\IJDAR\CPU_MODELS --output C:\IJDAR\new_run
py -3.11 -B cpu_replay.py rescore --raw-directory C:\IJDAR\new_run\raw --output new_run_scores.json
```

The setup helper targets CPython 3.11.1. The saved inventories describe the measured installation. Network availability, exact wheels, runtime libraries and native binary availability govern installation on another machine. The eight primary routes were rescored from archived predictions during packaging. The Windows setup and fresh inference commands were not executed on the separate packaging host. A fresh run measures timings on the machine that performed it.
