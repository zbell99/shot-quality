# Shot Quality

A machine learning pipeline that models shot quality from basketball tracking data and assesses shooter-specific skill. The project trains predictive models to estimate shot quality probability, identifies shooting talent via model residuals, and provides a leaderboard of player shooting performance.

## Project Structure

```
app/
├── main.py                     # FastAPI application entry point
└── modelcalcs/
    ├── data_cleaning.py        # Data cleaning and preprocessing
    ├── model_training.py       # Model training with multiple candidates
    ├── results_eval.py         # Evaluation and player leaderboard generation
    ├── helpers/
    │   ├── model_helpers.py    # Model utilities and helpers
    │   └── plotting_helpers.py # Visualization utilities
    ├── data/                   # Data storage
    │   ├── initial/            # Raw/initial datasets
    │   │   └── transformed/    # Cleaned data
    │   └── live/               # Live/update datasets
    │       └── transformed/    # Cleaned data
    └── results/                # Model outputs and leaderboard
        ├── initial/            # Results from initial training
        └── live/               # Results from live updates
sq-venv/                        # Python virtual environment
requirements.txt                # Project dependencies
```

## Setup & Installation

1. **Create and activate virtual environment** (already created as `sq-venv`):
   ```bash
   python -m venv sq-venv
   ```

   ```bash
   source sq-venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Pipeline

**Data Cleaning** (`modelcalcs/data_cleaning.py`):
- Prepares raw shot data for model training
- Handles data quality issues, missing values, and feature engineering

**Model Training** (`modelcalcs/model_training.py`):
- Trains multiple candidate models to predict shot make probability
- Records output metrics for model selection
- Compares different model architectures and hyperparameters

**Results Evaluation** (`modelcalcs/results_eval.py`):
- Evaluates model performance on holdout test set
- Assesses shooter-specific skill via model residuals
- Generates player leaderboard ranking shooting talent

**Helpers** (`modelcalcs/helpers/`):
- `model_helpers.py`: Model utilities and helper functions
- `plotting_helpers.py`: Visualization utilities for analysis and results

## Running the Application

**Start the API server**:
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Health check endpoint:
```bash
curl http://127.0.0.1:8000/health # GET request
```

Train endpoint:
```bash
curl http://127.0.0.1:8000/train?dataset=initial # GET request, with data folder as a parameter
```
