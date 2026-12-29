# Kinetic, neural network and hybrid modeling of direct dimethyl ether synthesis: effect of feed series on validation and number of experiments

Code and data for: A.W. Budiman, H. Susanto, T.S. Siadari, "Kinetic, neural network and hybrid modeling of direct dimethyl ether synthesis: effect of feed series on validation and number of experiments" (manuscript).

## Requirements

Python 3.12 or later, a C compiler (gcc or clang) and the packages in `requirements.txt`. On Windows, use WSL. `reactor.c` is compiled automatically on the first run.

    pip install -r requirements.txt
    sh run_all.sh        # everything, about 120 min on two cores
    sh run_all.sh 10     # quick trial with 10 bootstrap samples (the bootstrap intervals will then differ)

## Files

| File | Content |
|---|---|
| `reactor.c`, `reactor.py` | Plug-flow reactor with Peng-Robinson fugacities, data loading, definition of feed series and feed compositions |
| `models.py` | Five kinetic models, two error models, maximum likelihood regression |
| `01_fit.py` | Table 3 and the estimates of Table 4 |
| `verify_independent.py` | The same reactor model written separately in Python, compared with `reactor.c` (`--all` checks all 240 runs) |
| `02_bootstrap.py` | Bootstrap by feed series (Table 4) |
| `ann.py`, `03_validation.py` | Neural networks without and with element balances, hybrid model and cross-validation (Table 5 and Fig. 5) |
| `04_summary.py` | Case study (Table 6) and comparison of 208 values with `expected_values.csv` |
| `06_seed_test.py` | ANN and hybrid model of the case study with 12 sets of random numbers (Section 3.4) |
| `07_hydrogen_rich.py` | Case study with a hydrogen-rich feed, H2/COx = 4 (Section 3.4 and Fig. 7) |
| `08_hydrogen_balance.py` | Hydrogen balance of the neural network (Section 3.4) |
| `09_extrapolation.py` | Extrapolation to 180-300 C and 40-60 bar (Section 3.4 and Fig. 8) |
| `10_parity.py` | Parity data of the Graaf model (Section 3.1 and Fig. 2) |
| `11_synthetic.py` | Test of the validation methods and of the parameter intervals with synthetic data (Section 3.5 and Fig. 9) |
| `12_sensitivity.py` | Sensitivity of DME and COx conversion to the rate constants (Section 3.2 and Fig. 4), and the conditions of Abu-Dahrieh et al. (2012) |
| `13_error_structure.py` | Correlation between the species, AIC with a full covariance matrix, origin of the feed series error (Section 3.1) |
| `14_balanced_ann.py` | ANN with element balances in the case studies (Section 3.4) |
| `rate_net.py`, `reactor_net.c`, `15_rate_estimation.py` | Hybrid model in which a neural network estimates the reaction rates inside the reactor balance: training, cross-validation, external test, case study and extrapolation (Sections 2.4, 3.3 and 3.4) |
| `16_number_of_experiments.py` | Error for new feed series against the number of training experiments, spread over all series or taken as complete series (Section 3.6 and Fig. 10) |
| `05_figures.py` | Data figures (Figs. 3, 5 and 6) in simpler styling |

Results are written to `results/`; `results_reference/` holds the run used for the manuscript (Python 3.13.18, gcc 13.3.0, Linux). The networks are trained on one thread, so that a repeated run on the same computer gives identical results. On another computer the network and hybrid results can differ by a few percent.

## Data and licences

| File | Source | Licence |
|---|---|---|
| `data/DelgadoOtalvaro_2020.txt` | N. Delgado Otalvaro et al., React. Chem. Eng. 5 (2020) 949-960, https://doi.org/10.1039/d0re00041h | CC BY-NC 3.0 (non-commercial use only) |
| `data/DelgadoOtalvaro_2022.txt` | N. Delgado Otalvaro et al., Catalysts 12 (2022) 347, https://doi.org/10.3390/catal12030347 | CC BY 4.0 |

Both files are unchanged copies of the digitized data in https://github.com/VotsmeierGroup/bGRNN-kinetics (T. Kircher, M. Votsmeier, J. Catal. 461 (2026) 116958, https://doi.org/10.1016/j.jcat.2026.116958). The 11 hydrogen-rich experiments of K.L. Ng et al., Chem. Eng. Sci. 54 (1999) 3587-3592 were read from Fig. 1(c) of A. Bernardi et al., IFAC PapersOnLine 52-1 (2019) 335-340. The four experiments of the case study were typed from Table 8 and Figs. 9 and 10 of the 2020 paper. The code is released under the MIT licence (see LICENSE); this licence does not apply to the data.

## Use of AI

The code was written with the assistance of the AI tool Claude (Anthropic) in December 2026.
