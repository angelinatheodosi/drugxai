import ast
import config
import numpy as np
import pandas as pd
from functools import lru_cache
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina
from tdc.single_pred import Tox
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline

# Butina clustering of a dataset on Morgan fingerprints (Tanimoto distance)
# Molecules within `cutoff` distance of a cluster centre belong to that cluster 
# The clustering does not depend on the seed
# So it is cached and only computed once per dataset
# Returns a list of clusters (lists of row positions)
@lru_cache(maxsize=None)
def butina_clusters(smiles, cutoff=config.BUTINA_CUTOFF):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    # lower triangle of the distance matrix, the format that Butina.ClusterData expects
    dists = []
    for i in range(1, len(fps)):
        dists.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    return [list(c) for c in Butina.ClusterData(dists, len(fps), cutoff, isDistData=True)]

# Cluster split: whole Butina clusters go to one set only, so that test molecules have no close neighbours in train 
# The seed changes the order in which clusters are assigned
# Clusters larger than half the size of valid/test always go to train, so that one huge cluster cannot dominate a small set
# Fills train first, then valid, then test, using the fractions in config.SPLIT_FRAC
def butina_split(data, seed, cutoff=config.BUTINA_CUTOFF):
    n = len(data)
    clusters = butina_clusters(tuple(data["Drug"]), cutoff)
    n_train = int(n * config.SPLIT_FRAC[0])
    n_valid = int(n * config.SPLIT_FRAC[1])
    max_size = min(n - n_train - n_valid, n_valid) / 2  

    big   = [c for c in clusters if len(c) > max_size]
    small = [c for c in clusters if len(c) <= max_size]
    rng = np.random.RandomState(seed)
    order = big + [small[i] for i in rng.permutation(len(small))]

    split = np.empty(n, dtype=object)
    filled = 0
    for c in order:
        if filled < n_train:
            label = "train"
        elif filled < n_train + n_valid:
            label = "valid"
        else:
            label = "test"
        split[c] = label
        filled += len(c)
    out = data.copy()
    out["split"] = split
    return out.sort_values("split", key=lambda s: s.map({"train": 0, "valid": 1, "test": 2}),
                           kind="stable").reset_index(drop=True)

# Load dataset from TDC and split it ("scaffold", "random" or "butina"), defaults give the main experiment's split
def load_tdc_dataset(tdc_name, split_method="scaffold", seed=42):
    data = Tox(name=tdc_name)
    if split_method == "butina":
        # TDC has no cluster split, so it is computed here
        return butina_split(data.get_data(), seed)
    split_data = data.get_split(method=split_method, seed=seed)

    # Combine split sets
    df = pd.concat([split_data["train"], split_data["valid"], split_data["test"]], axis=0)
    df["split"] = (["train"] * len(split_data["train"])
                   + ["valid"] * len(split_data["valid"])
                   + ["test"] * len(split_data["test"]))
    return df.reset_index(drop=True)

# Assign a split to the molecules of a feature table (df) and return (df_with_split, seed_used)
def get_split(df: pd.DataFrame, tdc_name, method=config.MAIN_SPLIT, seed=config.SEEDS[0]):
    df = df.copy()  # the original df is not modified
    used_seed = seed
    for _ in range(config.MAX_SEED_TRIES):
        split_df = load_tdc_dataset(tdc_name, split_method=method, seed=used_seed)
        df["split"] = df["Drug_ID"].map(split_df.set_index("Drug_ID")["split"]) # map the split to the feature table by Drug_ID
        if (df.loc[df["split"] == "valid", config.LABEL_COL].nunique() == 2
                and df.loc[df["split"] == "test", config.LABEL_COL].nunique() == 2):
            return df, used_seed 
        used_seed += config.SEED_STEP # try a different seed if valid/test has a single class
    raise RuntimeError(f"No valid {method} split found for {tdc_name} starting from seed={seed}")

# Identify numeric feature columns by excluding label, split, and id columns
def get_feature_columns(df: pd.DataFrame, label_col="Y"):
    exclude_cols = {label_col, "split", "Drug", "Drug_ID"}
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    feat_cols = [c for c in numeric_cols if c not in exclude_cols]
    return feat_cols

# Build pipeline with tuned parameters and return it as a scikit-learn Pipeline object. 
def build_pipeline(mtype, params, y_train=None):
    spw = 1.0 # scale positive weight, default value
    if mtype == "xgb" and y_train is not None:
        neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
        spw = neg / pos if pos > 0 else 1.0

    if mtype == "logistic":
        model = LogisticRegression(
            max_iter=10000, class_weight="balanced", random_state=42,
            solver="liblinear", **params
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ])
    elif mtype == "rf":
        model = RandomForestClassifier(
            class_weight="balanced", random_state=42, n_jobs=-1, **params
        )
    elif mtype == "xgb":
        model = XGBClassifier(
            scale_pos_weight=spw, random_state=42, eval_metric="logloss", **params
        )
    else:
        raise ValueError(f"Unknown model type: {mtype}")

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model),
    ])

# Untuned settings used for the baseline comparison
BASELINE_PARAMS = {
    "logistic": {},
    "rf":  {"n_estimators": 100},
    "xgb": {"n_estimators": 100},
}

# Train and evaluate a model only on the baseline parameters 
def run_experiment(df: pd.DataFrame, model_type="logistic"):
    label_col = "Y"
    feat_cols = get_feature_columns(df, label_col=label_col)

    if "split" not in df.columns:
        raise ValueError("Split column not found in DataFrame.")

    # Isolate data subsets
    train_df = df[df["split"] == "train"].copy()
    valid_df = df[df["split"] == "valid"].copy()
    test_df  = df[df["split"] == "test"].copy()

    # Cleaning: replace inf with NaN and cap extreme values
    X_train = np.clip(train_df[feat_cols].replace([np.inf, -np.inf], np.nan).values, -1e30, 1e30)
    y_train = train_df[label_col].values

    X_valid = np.clip(valid_df[feat_cols].replace([np.inf, -np.inf], np.nan).values, -1e30, 1e30)
    y_valid = valid_df[label_col].values

    X_test = np.clip(test_df[feat_cols].replace([np.inf, -np.inf], np.nan).values, -1e30, 1e30)
    y_test = test_df[label_col].values

    if model_type not in BASELINE_PARAMS:
        raise ValueError(f"Unknown model_type: {model_type}")

    clf = build_pipeline(model_type, BASELINE_PARAMS[model_type], y_train)
    clf.fit(X_train, y_train)

    # Predict probabilities for evaluation
    p_valid = clf.predict_proba(X_valid)[:, 1]
    p_test  = clf.predict_proba(X_test)[:, 1]

    # In case of single class in a split, return NaN
    def compute_auc(y, p):
        if len(np.unique(y)) < 2: return np.nan
        return roc_auc_score(y, p)

    def compute_ap(y, p):
        if len(np.unique(y)) < 2: return np.nan
        return average_precision_score(y, p)

    return {
        "ROC-AUC": compute_auc(y_test, p_test),
        "PR-AUC": compute_ap(y_test, p_test),
        "valid_ROC-AUC": compute_auc(y_valid, p_valid),
        "valid_PR-AUC": compute_ap(y_valid, p_valid)
    }

# Return best model config per (dataset, features) keyed by valid_PR-AUC.
def load_best_models(tuning_csv="results/model_results.csv"):
    df = pd.read_csv(tuning_csv)
    best = {}
    for (dataset, ftype), group in df.groupby(["dataset", "features"]):
        row = group.loc[group["valid_PR-AUC"].idxmax()]
        raw_params = ast.literal_eval(row["best_params"])
        params = {k.replace("model__", ""): v for k, v in raw_params.items()}
        best[(dataset, ftype)] = {"mtype": row["model"], "params": params}
    return best


