# DiadFit web app

Browser front end for the Fermi diad fitting workflow (steps 1 to 4 of the
[worked examples](https://diadfit.readthedocs.io/en/latest/worked_examples_diads.html)) for WITEC spectra.
No Python needed for users.

| Page | What it does | Notebook equivalent |
|---|---|---|
| Data | Upload spectra and WITEC metadata (separate files or one .zip), or load Example 1a | Step 1, first cells |
| 1 · Neon lines | Fit one Ne spectrum to check the settings, fit them all, filter outliers, build the drift-correction model | `Step1_Fit_Your_Ne_Lines` |
| 2 · Classify diads | Approximate fits, cosmic ray removal, sort spectra into weak, medium and strong groups | `Step2_Filtering_Numerical` |
| 3 · Fit diads | Per-group settings, check the fit on any spectrum, fit the whole group | `Step3_FitAll_Together` |
| 4 · Combine and export | Merge fits with metadata, apply the Ne correction, optional densimeter, Excel download | `Step4_Stitch_Outputs_Together` |

Default settings are those of the Example 1a notebooks. With the Example 1a data the app gives the same
Ne correction factors, groups and diad splittings as the notebooks.

## Run locally

```
pip install -r WebApp/requirements.txt
streamlit run WebApp/diadfit_app.py
```

## Deploy (free)

1. Push to GitHub.
2. Go to https://share.streamlit.io, sign in with GitHub, and create an app.
3. Repository `PennyWieser/DiadFit`, branch `main`, main file path `WebApp/diadfit_app.py` (case-sensitive).

The example data come from `docs/Examples/Fitting_Fermi_Diads/Example1a_Gas_Cell_Calibration` in this repository,
so deploy the whole repository. The app installs DiadFit from PyPI (pinned in `requirements.txt`); after a new
release, bump the pin and push.

## Notes

- Each user's files go in a temporary folder for their session only.
- DiadFit's Ne-line loops use `tqdm.notebook` and its cosmic ray filter calls IPython's `display()`; the app swaps
  in plain equivalents at import, so `ipywidgets` is not needed.
- Batch fits run without figures (about 1 s per spectrum); figures are drawn only for the spectrum being checked.
- HORIBA and other instruments that need file timestamps are not supported yet: uploaded files lose their timestamps.
