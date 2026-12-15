# Running the DiadFit app locally

The DiadFit app provides a graphical interface for processing Raman spectra, without having to write Python code or use Jupyter notebooks. It also allows more interactive adjustment of backgrounds than the old jupyter notebook version

Running the app locally has several advantages:

- All data processing takes place on your own computer.
- Your spectra are not uploaded to an external server.
- You can take advantage of your computer's CPU and memory.
- You are not reliant on the availability of the hosted Streamlit app.
- If you run too many spectra on the web app, you will crash it!

## 1. Install Miniconda

If you do not already have Anaconda, Miniconda or Miniforge installed, download and install [Miniconda](https://docs.anaconda.com/miniconda/).

Once installed, open:

- **Windows:** Anaconda Prompt (search for this in the Start menu).
- **Mac:** Terminal (found under Applications → Utilities).
- **Linux:** Terminal.

## 2. Create a Python environment

We recommend creating a dedicated environment for the DiadFit app to avoid conflicts with other Python packages you may have installed.

Run the following command:

```bash
conda create -n diadfit-app python=3.12 pip -y
```

Then activate the environment:

```bash
conda activate diadfit-app
```

You should now see `(diadfit-app)` at the beginning of your command prompt.

## 3. Download the app

Navigate to the [DiadFit WebApp folder on GitHub](https://github.com/PennyWieser/DiadFit/tree/main/WebApp).

Download the following two files:

- `diadfit_app.py`
- `requirements.txt`

Save both files in the same folder on your computer.

You do not need to download the entire DiadFit repository or install DiadFit separately. The requirements file will automatically install DiadFit and its required dependencies.

**Optional:** If you would like to use the built-in Example 1a dataset, download the entire [DiadFit repository](https://github.com/PennyWieser/DiadFit) by clicking the green **Code** button, selecting **Download ZIP**, and extracting the ZIP file. The example dataset must remain in its original location relative to the WebApp folder.

## 4. Navigate to the app folder

In your terminal or Anaconda Prompt, use the `cd` command to navigate to the folder where you saved the two files.

For example, if you saved them in a folder called `DiadFitApp` in your Downloads folder:

**Windows:**

```bash
cd "%USERPROFILE%\Downloads\DiadFitApp"
```

**Mac or Linux:**

```bash
cd ~/Downloads/DiadFitApp
```

If you downloaded the entire repository, navigate into its `WebApp` folder instead.

You can check that you are in the correct folder by typing `dir` on Windows or `ls` on Mac/Linux. You should see `diadfit_app.py` and `requirements.txt`.

## 5. Install the required packages

Run:

```bash
python -m pip install --upgrade pip
```

Then:

```bash
python -m pip install -r requirements.txt
```

This installs DiadFit, Streamlit, Altair, OpenPyXL and their required dependencies, including the scientific Python packages used by DiadFit.

Also install CoolProp to enable equation-of-state calculations:

```bash
python -m pip install CoolProp
```

You can check that the main packages have installed successfully by running:

```bash
python -c "import DiadFit, streamlit, CoolProp; print('Installation successful')"
```

You only need to perform these installation steps once.

## 6. Launch the DiadFit app

Make sure your `diadfit-app` environment is activated and that you are in the folder containing `diadfit_app.py`.

Run:

```bash
python -m streamlit run diadfit_app.py
```

The app should automatically open in your default web browser.

If it does not open automatically, navigate to:

http://localhost:8501

Although the app runs in your browser, the Python calculations are performed locally on your computer.

**Keep your terminal window open while using the app.**

## 7. Process your data

Select **Upload files** on the Data page of the app and load your Raman spectra and any associated metadata.

If you downloaded the entire DiadFit repository, you can also load the built-in Example 1a gas-cell calibration dataset.

If you only downloaded the two app files, the built-in example will not be available, but you can still upload and process your own data.

Make sure to download your results before closing the app, as session data are stored in temporary folders.

## 8. Close the app

To stop the app, return to your terminal window and press:

```text
Ctrl + C
```

You can then close the terminal.

## 9. Relaunch the app in the future

You do not need to reinstall the packages each time you want to use the app.

Simply open Anaconda Prompt or Terminal and:

1. Activate the environment:

```bash
conda activate diadfit-app
```

2. Navigate to the folder containing `diadfit_app.py`.

3. Launch the app:

```bash
python -m streamlit run diadfit_app.py
```

## 10. Updating the app

To update the app, download the latest versions of `diadfit_app.py` and `requirements.txt` from GitHub, replacing your existing copies.

Activate your environment, navigate to the app folder and run:

```bash
python -m pip install --upgrade -r requirements.txt
```

Then launch the app as normal.

## Troubleshooting

**Conda is not recognised**

On Windows, ensure you are using Anaconda Prompt rather than the standard Command Prompt.

**ModuleNotFoundError**

Make sure you have activated the `diadfit-app` environment and installed the requirements.

**File does not exist: diadfit_app.py**

Check that your terminal is in the folder containing the app Python file.

**The example dataset is missing**

The built-in example requires the full DiadFit repository. Alternatively, select Upload files to process your own spectra.

**The interactive plots are not loading**

Some interactive plots require an internet connection to load the Plotly JavaScript library. If these plots are unavailable, use the alternative numerical inputs or selection controls provided in the app.

**The app will not accept more than 400 spectra**

The app currently has a limit of 400 spectra per session, including when running locally. For larger datasets, split your dataset into smaller sessions or use the DiadFit Jupyter notebook workflows.

## Further information

- [DiadFit documentation](https://diadfit.readthedocs.io/)
- [DiadFit GitHub repository](https://github.com/PennyWieser/DiadFit)
- [DiadFit worked examples](https://diadfit.readthedocs.io/en/latest/worked_examples_diads.html)

If you encounter a problem, please open an issue on the DiadFit GitHub repository, including your operating system and any error messages displayed in your terminal.