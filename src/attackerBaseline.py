from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline 
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    precision_recall_curve,
    f1_score,
    precision_score,
    recall_score, 
    roc_auc_score
)

from databaseGenerator import lam_folder_name
from diagnostic_granularity import build_cell_table
import databaseConfigurations
import commonPipeline
import json
import fold_functions


OUTPUT_DIR = databaseConfigurations.RESULTS_DIR / "AttackerBaseline"

TARGET = "necessity_high"
SMALL_CELL = 5

def build_pipeline(qi_columns):
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'),
            qi_columns)
        ]
    )
    
    pipeline = Pipeline(steps=([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, random_state=databaseConfigurations.ATTACKER_MODEL_SEED))
    ]))

    return pipeline


def cross_validate(dataset_aux, qi_columns, folds_path):
    folded =  fold_functions.prepare_dataset(folds_path,dataset_aux)
    
    folded["prob"] = np.nan
    
    for fold in range(databaseConfigurations.N_FOLDS):
        test_mask = folded["strata"] == fold
        test_part = folded[folded["strata"] == fold]
        train_part = folded[folded["strata"] != fold]

        model = build_pipeline(qi_columns)

        model.fit(train_part[qi_columns], train_part[TARGET])
            
        folded.loc[test_mask, "prob"] = model.predict_proba(test_part[qi_columns])[:,1]

    return folded

def choose_thresholds(y_true, y_prob):
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    
    precision = precision[:-1]
    recall = recall[:-1]
    
    f1 = np.divide(
        2 * precision * recall,
        precision + recall, 
        out=np.zeros_like(precision),
        where=(precision + recall) > 0
    )
    
    return float(thresholds[np.argmax(f1)])


def compute_metrics(y_true, y_prob, threshold):
    prevalence = y_true.mean()
    y_pred = (y_prob >= threshold).astype(int)

    return {
        "n": len(y_prob),
        "prevalence": prevalence,
        "threshold": threshold,
        "precision": precision_score(y_true,y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "trivial_f1": 2 * prevalence / (1 + prevalence),
        "roc_auc": roc_auc_score(y_true, y_prob) if y_true.nunique() == 2 else np.nan
    }    

    
def attackerBaseline(data_root=None, output_root=None):
    base_data_dir = databaseConfigurations.DATA_DIR if data_root is None else Path(data_root)
    output_dir = OUTPUT_DIR if output_root is None else Path(output_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cell_columns = list(databaseConfigurations.CELL_COLUMNS)
    qi_columns = list(databaseConfigurations.RISK_QI_COLUMNS)
    rows, locations = [], []
    
    for scenario_name, lam in databaseConfigurations.LAMBDA_SCENARIOS.items():
        folder = lam_folder_name(lam)
        base = {"scenario": scenario_name, "lam": lam}
    
        dataset_d = commonPipeline.load_and_validate_dataset(
            base_data_dir / folder / "dataset_d.csv",
            size=databaseConfigurations.SAMPLE_SIZE,
            lam=lam,
            id_prefix=databaseConfigurations.ID_PREFIX_POP,
        )

        dataset_aux = commonPipeline.load_and_validate_dataset(
            base_data_dir / folder / "dataset_at.csv",
            size=databaseConfigurations.ATTACKER_SAMPLE_SIZE,
            lam=lam,
            id_prefix=databaseConfigurations.ID_PREFIX_AT
        )

        # attack informed

        folds_path = output_dir / "folds" / f"folds_{folder}.csv"
        probability_result = cross_validate(dataset_aux,qi_columns,folds_path)
        best_threshold = choose_thresholds(probability_result[TARGET], probability_result["prob"])
        informed_attack_metrics = compute_metrics(probability_result[TARGET], probability_result["prob"], best_threshold)

        rows.append({
            **base, 
            "evaluation": "cv_aux", 
            "group": "All", 
            "cell_size": "all",
            **informed_attack_metrics
        })

        #final model

        final_model = build_pipeline(qi_columns).fit(dataset_aux[qi_columns], dataset_aux[TARGET])

        # attack with table
        baseline_cells = build_cell_table(dataset_d,cell_columns)
        targets = dataset_d.merge(baseline_cells[qi_columns + ["n_total", "rate"]], on=qi_columns, how="left", validate="many_to_one")

        if len(targets) != len(dataset_d) or targets["rate"].isna().any():
            raise ValueError("Some targets were not matched to a cell")

        
        targets["prob_without"] = final_model.predict_proba(targets[qi_columns])[:, 1]

        # metrics by group and by cell size
        for group in ["ALL"] + databaseConfigurations.GROUP_ORDER:
            in_group = targets if group == "ALL" else targets[targets["group"] == group]
            subsets = {
                "all": in_group,
                "n<5": in_group[in_group["n_total"] < SMALL_CELL],
                "n>=5": in_group[in_group["n_total"] >= SMALL_CELL]
            }

            for cell_size, part in subsets.items():
                if part.empty:
                    continue

                for evaluation, column in [("without_table", "prob_without"),("with_table", "rate")]:
                    row = {
                        **base,
                        "evaluation": evaluation,
                        "group": group,
                        "cell_size": cell_size,
                        **compute_metrics(part[TARGET], part[column], best_threshold)
                    }

                    if evaluation == "with_table":
                        row["pct_certain"] = part['rate'].isin([0.0,1.0]).mean() * 100

                    rows.append(row)

        # Explorer attacker

        location = baseline_cells.groupby(["group", "municipality"], as_index=False)["n_total"].sum()
        location["pct_of_group"] = (
            location["n_total"] / location.groupby("group")["n_total"].transform("sum") * 100)
        locations.append(location.assign(**base))

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "baseline_attack.csv", index=False, encoding="utf-8")
    pd.concat(locations).to_csv(
        output_dir / "baseline_explorer_location.csv", index=False, encoding="utf-8")

    print(results[results["cell_size"] == "all"].to_string(index=False))


if __name__ == "__main__":
    attackerBaseline()