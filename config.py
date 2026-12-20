"""
Central configuration of the project.

Every experiment script should read the datasets, feature sets, models, splits
and seeds from here
"""

# Datasets: short name used in file names -> name of the dataset in TDC
DATASETS = {
    "clintox":       "ClinTox",
    "carcinogens":   "Carcinogens_Lagunin",
    "skin_reaction": "Skin_Reaction",
}

# Names used in plots and tables
DISPLAY_NAMES = {
    "clintox":       "ClinTox",
    "carcinogens":   "Carcinogens",
    "skin_reaction": "Skin Reaction",
}

# Molecular representations that are compared
FEATURE_SETS = ["rdkit", "chemberta"]

# Model types
MODEL_TYPES = ["logistic", "rf", "xgb"]

# Label column of the TDC datasets and the columns that are never features
LABEL_COL = "Y"
NON_FEATURE_COLS = {LABEL_COL, "split", "Drug", "Drug_ID"}

# Splits that are implemented
SPLITS = ["scaffold", "random", "butina"]
MAIN_SPLIT = "scaffold"      # split used for the main results (tuning, SHAP, curves, figures)

# Butina cluster split: Tanimoto distance cutoff of the clustering
BUTINA_CUTOFF = 0.7
SPLIT_FRAC = [0.7, 0.1, 0.2]  # train/valid/test fractions (the same as the TDC default in scaffold and random splits)

# Seeds of the splits. 42 is the default seed of the main experiment
SEEDS = [42, 1, 2, 3, 4]
SEED_STEP = 100              # replacement seed = seed + SEED_STEP when valid/test of a split has a single class
MAX_SEED_TRIES = 10          # maximum number of replacements before giving up
MODEL_SEED = 42              # random_state of the models (currently hardcoded in utils.py and tuning_models.py)

# Folders
DATA_DIR = "data"
RESULTS_DIR = "results"

# Path of the CSV that contains the features of a dataset, e.g. data/clintox_rdkit.csv
def feature_path(dataset, feature_set):
    return f"{DATA_DIR}/{dataset}_{feature_set}.csv"
