# Principal Component Entropy for EEG Synchronisation
 
How does global brain synchronisation change between rest and mental arithmetic?
Project based on Diambra et al. (2026), *Scientific Reports* 16, 8031. Slides: [BSP.pdf](.Presentation/BSP.pdf)
 
## Method
Principal Component Entropy (PCE) is the normalised Shannon entropy of the eigenvalues of the EEG covariance matrix. Low PCE means high synchronisation.
 
Signals are split into frequency bands (Hann-window FIR filters) and PCE is evaluated by scalp region. Preprocessing variants are compared, and surrogate signals are used as a control.
 
## Data
[EEG During Mental Arithmetic Tasks](https://physionet.org/content/eegmat/) (Zyma et al., 2019): 36 participants, 19 channels, at rest and during a calculation task.
 
## Main results
- PCE generally increases from rest to task (lower synchronisation), with more significant results for good counters.
- No comparison between good and poor counters was significant after FDR correction, although some showed moderate or large effect sizes.
 
## Repository
| File | Content |
|---|---|
| `arithmetic.ipynb` | Main analysis and statistical tests |
| `comparison.ipynb` | Effect of preprocessing choices |
| `visualize.ipynb` | Figures |
| `_PCE.py`, `_processing.py`, `_functions.py` | PCE, signal processing, effect sizes |
| `results/` | Output tables and plots |
 
## How to run
```bash
pip install jupyter numpy pandas scipy mne matplotlib seaborn
```
Then run `arithmetic.ipynb`.
 
