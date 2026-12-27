# Three counterexamples in quantitative research

[中文](README.md) · [Executed notebook in Chinese](walkthrough.ipynb) · [Numerical results](summary.json) · [Tests](tests/)

Can a high cross-sectional rank correlation survive a within-group comparison? I use three controlled experiments to test when an apparently persuasive result can be misleading. All observations are synthetic. The examples contain no market data or realized trading performance.

## 1. When is a training label knowable?

The label spans an asset’s next observed quote, followed by an asset-specific publication lag. At the start of period 4, only four of nine historical rows have published labels. Three outcomes have yet to form and two await publication. Changing future prices or removing future observations must leave the training sample unchanged.

![Availability of nine historical labels](figures/timing.png)

[Implementation](lab/clock.py) · [Time boundary tests](tests/test_clock.py)

## 2. Is the ranking informative within groups?

Each of 72 periods contains four groups of 24 observations. The score is a group offset plus a standard normal shock. The first target shares only the group offset and has independent noise. The second adds half the score shock to that same target. This matched positive control lets us verify that within-group ranking still detects a known relationship.

![Matched cross-sectional rank correlation estimates](figures/rank.png)

With only the group effect, mean pooled Spearman correlation is 0.622 and the mean within-group correlation is 0.002. Adding the within-group link raises the latter to 0.411. These are descriptive correlations on different rankings. Their difference is not a decomposition of returns.

I average valid group correlations equally within each period, then compare both estimators over matching periods. Ties receive average ranks. Constant slices and slices with fewer than three valid pairs have undefined correlation. The pooled measure retains valid observations from small groups.

[Implementation](lab/rank.py) · [Hand-worked cases](tests/test_rank.py)

## 3. How often does a false discovery appear?

I draw independent uniform p-values under the global null, then apply both the raw 5% cutoff and the Benjamini–Hochberg step-up procedure to the same draws. With 48 tests per family and 6,000 repetitions, the raw probability of at least one rejection is 90.85%, close to the exact 91.47%. The adjusted frequency is 4.58%.

![False discoveries under the global null](figures/discoveries.png)

Under the global null every rejection is false, so the false discovery rate equals the probability of any rejection. This equivalence does not generally hold in a mixture of nulls and alternatives. The independence assumption also matters for the theoretical benchmark.

[Implementation](lab/discovery.py) · [Simulation checks](tests/test_discovery.py)

## Reproduce

From the repository root, in a clean Python environment, run

```bash
python -m pip install -r requirements.txt
python -m lab.study
python -m pytest -q
python -m lab.figures
```

The numerical snapshot is tested against a fresh run. All examples run offline after setup. To edit the notebook, install JupyterLab and open `walkthrough.ipynb` from the repository root. See [study.py](lab/study.py) for the seeds and defaults.

Personal research portfolio with AI-assisted implementation and testing.
