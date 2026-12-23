# ND-Flux

Python code and data for the ND-Flux model, which simulates nitrogen transformation in vegetated biofilters during wet events and the dry periods between them. It was used in the following paper:

Kamilya, T., Wijesiri, B., Srivastava, A., Shi, L., Prodanovic, V., Fowdar, H., McCarthy, D., Deletic, A., Zhang, K., Cook, P., Egodawatta, P. Process-based modelling and AI-guided design of vegetated biofilters for enhanced nitrogen removal. Submitted for publication.

## Scripts

- `Nitrification_Denitrification_Final_ANN_design.py`: the ND-Flux model, with MCMC calibration and validation
- `ndflux_design_bo.py`: design search using Bayesian optimisation
- `MPiRe_wastewater_columns.py`, `MPiRe_greywater_columns.py`, `MPiRe_QUU_columns.py`: water flow simulations for each set of columns, adapted from MPiRe (Randelovic et al., 2016) and its plant version (Shen et al., 2018)

## Data

The `data` folder has the measured outflow concentrations and the simulated flows.

- `experimental_data1.csv` to `experimental_data6.csv`: wastewater columns, events A1 to A6 (Prodanovic et al., 2026)
- `experimental_data_orgn1.csv` to `experimental_data_orgn3.csv`: greywater columns, events O1 to O3 (Fowdar et al., 2017)
- `QUU_observations.csv`: sewer overflow columns, short and tall, sampled in three 5 L fractions
- `MPiRe_output_*.xlsx`: flows from the MPiRe scripts

Concentrations are in mg/L (as N for the nitrogen species), flows in mL/s and time in seconds. Columns ending in `_sz` are outflow concentrations.

In the wastewater and greywater flow files, the `Parameters` sheet and the saturated zone volume are from the last Monte Carlo run. The base values are in the scripts.

## Running the code

We used Python 3.13 in Visual Studio Code. Install the packages first:

```
pip install -r requirements.txt
```

Then run the model, with the `data` folder next to the scripts:

```
python Nitrification_Denitrification_Final_ANN_design.py
```

This runs the calibration, the validation and then the design search for the QUU columns. Results are saved in a new `Run_...` folder. The full run took about two days on 24 cores. For a quick check, change `RUN_PRESET` to `'test'` and `CPU_WORKERS` to `'auto'` in the script.

To repeat only the design search with a finished run:

```
python ndflux_design_bo.py <run folder> --case quu --no-random-baseline
```

The MPiRe scripts are only needed to produce the flow files again. For the wastewater and greywater columns, choose option 1 when asked and rename the output file. The inflow rate and dosing time are set in the script:

| Flow file | Inflow (mL/s) | Dosing (min) |
|---|---|---|
| MPiRe_output_130 | 4.5 | 110 |
| MPiRe_output_65 | 2.25 | 220 |
| MPiRe_output_HLR110 | 1.38 | 61 |
| MPiRe_output_HLR55 | 0.69 | 121 |

The random draws in these two scripts are not seeded, so the flows change slightly each time. The QUU flow files are the baseline run with `record_h` set to 24, averaged to 60 s.

## Starting conditions for validation

Each validation event starts from the outflow measured in the calibration event with the closest inflow NH4-N, scaled by the inflow inorganic nitrogen. The outflow fraction forecasts and the design search start from the simulated periodic state.

## References

Fowdar, H.S., Hatt, B.E., Breen, P., Cook, P.L.M., Deletic, A., 2017. Designing living walls for greywater treatment. Water Research 110, 218-232.

Prodanovic, V., Yuan, L., Deletic, A., Zhang, K., 2026. Nitrogen removal from high-ammonia wastewater using vegetated biofiltration systems: Insights from 18-month mesocosm study. Bioresource Technology 447, 134183.

Randelovic, A., Zhang, K., Jacimovic, N., McCarthy, D., Deletic, A., 2016. Stormwater biofilter treatment model (MPiRe) for selected micro-pollutants. Water Research 89, 180-191.

Shen, P., Deletic, A., Urich, C., Chandrasena, G.I., McCarthy, D.T., 2018. Stormwater biofilter treatment model for faecal microorganisms. Science of the Total Environment 630, 992-1002.

## Contact

Tuhin Kamilya (developer) and Prasanna Egodawatta (p.egodawatta@qut.edu.au), Queensland University of Technology. Please contact us before reusing the code or data, and cite the paper above.
