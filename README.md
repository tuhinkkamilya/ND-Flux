# ND-Flux

Python code for the ND-Flux model, which simulates nitrogen transformation in vegetated biofilters during wet events and the dry periods between them. It was used in the following paper:

Kamilya, T., Wijesiri, B., Srivastava, A., Shi, L., Prodanovic, V., Fowdar, H., McCarthy, D., Deletic, A., Zhang, K., Cook, P., Egodawatta, P. Process-based modelling and AI-guided design of vegetated biofilters for enhanced nitrogen removal. Submitted for publication.

## Scripts

- `Nitrification_Denitrification_Final_ANN_design.py`: the ND-Flux model, with MCMC calibration and validation
- `ndflux_design_bo.py`: design search using Bayesian optimisation
- `MPiRe_wastewater_columns.py`, `MPiRe_greywater_columns.py`, `MPiRe_QUU_columns.py`: water flow simulations for each set of columns, adapted from MPiRe (Randelovic et al., 2016) and its plant version (Shen et al., 2018)

## Running the code

We used Python 3.13 in Visual Studio Code. Install the packages first:

```
pip install -r requirements.txt
```

Then run the model, with the input files in a folder named `data`:

```
python Nitrification_Denitrification_Final_ANN_design.py
```

This runs the calibration, the validation and then the design search for the QUU columns. Results are saved in a new `Run_...` folder. The full run took about two days on 24 cores. For a quick check, change `RUN_PRESET` to `'test'` and `CPU_WORKERS` to `'auto'` in the script.

To repeat only the design search with a finished run:

```
python ndflux_design_bo.py <run folder> --case quu --no-random-baseline
```

The MPiRe scripts produce the flow files. For the wastewater and greywater columns, choose option 1 when asked and rename the output file. The inflow rate and dosing time are set in the script. The random draws in these two scripts are not seeded, so the flows change slightly each time. The QUU flow files are the baseline run with `record_h` set to 24, averaged to 60 s.

## Starting conditions for validation

Each validation event starts from the outflow measured in the calibration event with the closest inflow NH4-N, scaled by the inflow inorganic nitrogen. The outflow fraction forecasts and the design search start from the simulated periodic state.

## References

Randelovic, A., Zhang, K., Jacimovic, N., McCarthy, D., Deletic, A., 2016. Stormwater biofilter treatment model (MPiRe) for selected micro-pollutants. Water Research 89, 180-191.

Shen, P., Deletic, A., Urich, C., Chandrasena, G.I., McCarthy, D.T., 2018. Stormwater biofilter treatment model for faecal microorganisms. Science of the Total Environment 630, 992-1002.

## Contact

Tuhin Kamilya (developer) and Prasanna Egodawatta (p.egodawatta@qut.edu.au), Queensland University of Technology. Please contact us for the data or before reusing the code, and cite the paper above.
