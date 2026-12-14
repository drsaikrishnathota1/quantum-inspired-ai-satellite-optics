# When does a second probe improve mean transmission estimates in satellite optical links?

Reproduction materials for a numerical study of threshold photodetection. All data are synthetic. No flight measurements or quantum hardware were used.

## Reproduce

Tested with Python 3.12.16. From the repository root on macOS or Linux:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
bash reproduce.sh
```

The scripts regenerate local outputs. For the full parameter settings, seeds and file descriptions see [code notes](code/README.md). The main analysis compares 2N gates and 3N expected effective photons per design across 13 budgets, 882 fixed channels and 500 repetitions. See [main results](code/matched.csv) and [secondary kernel comparisons](code/comparison.csv).

## Results

![Error across photon budgets for aperture and two-state fading](Figure1.png)

At N = 100,000 the two-level midpoint reduced grid-averaged aperture MAE by 57.4% relative to matched single-level inversion. This depends on the grid weights. Only 214 of 441 aperture settings improved.

![Signed error gain across normalized aperture and pointing jitter](Figure2.png)

Blue indicates lower error with two levels. These results concern mean transmission, not availability or a quantum advantage. Checks in verify.py test numerical consistency. Independent replication remains welcome.

[Vector figure 1](Figure1.pdf) · [Vector figure 2](Figure2.pdf)
