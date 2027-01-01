from pathlib import Path


import numpy as np
import pandas as pd


import databaseConfigurations
import commonPipeline
from attackerBaseline import build_pipeline, cross_validate, choose_thresholds, compute_metrics
from diagnostic_granularity import lam_folder_name, build_cell_table, allocation_metrics


OUTPUT_DIR = databaseConfigurations.RESULTS_DIR / "Generalization"
ATTACKER_DIR = databaseConfigurations.RESULTS_DIR / "AttackerBaseline"


GEO_COLUMNS = ["macroregion", "region", "municipality"]
TARGET_COLUMN = "necessity_high"
MINORITIES = ["Minority P", "Minority R"]
SMALL_CELL = 5 

def level_columns(columns):
    cell_columns = list(columns)
    geo = []

    for column in GEO_COLUMNS:
        if column in cell_columns:
            geo.append(column)

    qi_columns = geo[-1:] + [column for column in cell_columns if column not in GEO_COLUMNS]

    return cell_columns, qi_columns, (geo[-1] if geo else None)


def granularity_metrics(cells, group):
    part = cells[cells["n_total"] > 0]

    if group != "All":
        part = part[part["group"] == group]

    total = part["n_total"].sum()

    return {
        "n_cells": len(part),
        "min_size": part["n_total"].min(),
        "pct_small": part.loc[part["n_total"] < SMALL_CELL, "n_total"].sum() / total * 100,
        "pct_homogeneous": part.loc[part["rate"].isin([0, 1]), "n_total"].sum() / total * 100
    }

def allocation_rows(summary, baseline, cells, base):
    rows = []

    total_high = sum(v["n_high"] for v in summary["by_group"].values())
    base_total_high = sum(v["n_high"] for v in summary["by_group"].values())

    for group in ["All"] + databaseConfigurations.GROUP_ORDER:
        if group == "All":
            urgent = summary["urgent_helped"]
            base_urgent = baseline["urgent_helped"]
            recall = urgent / total_high
            base_recall = base_urgent / base_total_high
            precision = summary["precision"]
            delta_precision = precision - baseline["precision"]
        else:
            stats = summary["by_group"][group]
            base_stats = baseline["by_group"][group]
            recall = stats["recall"]
            base_recall = base_stats["recall"]
            urgent = recall * stats["n_high"]
            base_urgent = base_recall * base_stats["n_high"]
            precision = delta_precision = np.nan

    rows.append({
        **base,
        **granularity_metrics(cells, group),
        "precision": precision,
        "delta_precision": delta_precision,
        "urgent_helped": urgent,
        "delta_urgent_helped": urgent - base_urgent,
        "recall": recall,
        "delta_recall": recall - base_recall
    })

    return rows


def informed_attack(dataset_d, dataset_aux, cells, qi_columns, folds_path, base):
    cv = cross_validate(dataset_aux, qi_columns, folds_path)
    threshold = choose_thresholds(cv[TARGET_COLUMN], cv["prob"])
    model = build_pipeline(qi_columns).fit(dataset_aux[qi_columns], dataset_aux[TARGET_COLUMN])

    targets = dataset_d.merge(
        cells[qi_columns + ["n_total", "rate"]],
        on=qi_columns, how="left", validate="many_to_one"
    )

    if len(targets) != len(dataset_d) or targets["rate"].isna().any():
        raise ValueError(f"Some targets were not matched to a cell")

    targets["probabilities"] = model.predict_proba(targets[qi_columns])[:,1]


    rows = []
    for group in ["All"] + databaseConfigurations.GROUP_ORDER:
        in_group = targets if group == "All" else targets[targets["group"] == group]

        subsets = {
            "all": in_group,
            "n < 5": in_group[in_group["n_total"] < SMALL_CELL],
            "n >= 5": in_group[in_group["n_total"] >= SMALL_CELL]
        }

        for cell_size, part in subsets.items():
            if part.empty:
                continue

            f1_without_table = 0

            for evaluation, column in [("without_table", "probabilities"),("with_table", "rate")]:
                row = {
                    **base,
                    "evaluation": evaluation,
                    "group": group,
                    "cell_size": cell_size,
                    **compute_metrics(part[TARGET_COLUMN], part[column],threshold)
                }

                if evaluation == "without_table":
                    f1_without_score = row["f1"]

                else:
                    row["pct_certain"] = part[column].isin([0.0,1.0]).mean() * 100

                row["f1_gain"] = row["f1"] - f1_without_table
                rows.append(row)

    return rows



def explorer_attack(dataset_d, cells, geo, base):
    rows = []
    
    if geo is None: 
        return rows

    for minority in MINORITIES:
        group_cells = cells[cells["group"] == minority]
        counts = group_cells.groupby(geo)["n_total"].sum()
        selected = counts.idxmax()

        people = dataset_d[dataset_d["group"] == minority]
        true_municipality = people["municipality"].value_counts().idxmax()
        true_area = dataset_d.loc[dataset_d["municipality"] == true_municipality, geo].iloc[0]

        rows.append({
            **base,
            "group": minority,
            "geo_level": geo,
            "selected_area": selected,
            "true_municipality": true_municipality,
            "contains_true_municipality": int(selected == true_area),
            "pct_group_in_selected": counts.loc[selected] / counts.sum() * 100,
            "pct_population_in_selected": (dataset_d[geo] == selected).mean() * 100,
        })

    return rows


def generalizationMechanism(data_root=None, output_root=None):

    data_dir = databaseConfigurations.DATA_DIR if data_root is None else Path(data_root)
    output_dir = OUTPUT_DIR if output_root is None else Path(output_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    rows = []
    attack_rows = []
    explorer_attack_rows = []

    for scenario_name, lam in databaseConfigurations.LAMBDA_SCENARIOS.items():
        folder = lam_folder_name(lam)

        dataset_d = commonPipeline.load_and_validate_dataset(
                data_dir / folder / "dataset_d.csv",
                size=databaseConfigurations.SAMPLE_SIZE,
                lam=lam,
                id_prefix=databaseConfigurations.ID_PREFIX_POP,
        )

        dataset_aux = commonPipeline.load_and_validate_dataset(
            data_dir / folder / "dataset_at.csv",
            size=databaseConfigurations.ATTACKER_SAMPLE_SIZE,
            lam=lam,
            id_prefix=databaseConfigurations.ID_PREFIX_AT
        )

        folds_path = ATTACKER_DIR / "folds" / f"folds_{folder}.csv" 

        base_columns = list(databaseConfigurations.CELL_COLUMNS)

        cells = build_cell_table(dataset_d,base_columns) 

        baseline, _ = allocation_metrics(cells, base_columns)
    
        for level_name, columns in databaseConfigurations.GENERALIZATION_LEVELS.items():
            cell_columns, qi_columns, geo = level_columns(columns)

            cells = build_cell_table(dataset_d, cell_columns)

            if cells["n_total"].sum() != databaseConfigurations.SAMPLE_SIZE:
                raise ValueError(f"People lost in level {level_name}")

            summary, _ = allocation_metrics(cells, cell_columns)

            if level_name == "L0_BASE" and not np.isclose(summary["urgent_helped"], baseline["urgent_helped"]):
                raise ValueError(f"Control test failed: lam={lam}")

            base = {
                "scenario": scenario_name,
                "lam": lam, 
                "level": level_name
            }

            rows.extend(allocation_rows(summary, baseline, cells, base))
            attack_rows.extend(informed_attack(dataset_d,dataset_aux, cells, qi_columns, folds_path, base))
            explorer_attack_rows.extend(explorer_attack(dataset_d, cells, geo, base))

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "generalization_results.csv", index=False, encoding="utf-8")
    
    attack_results = pd.DataFrame(attack_rows)
    attack_results.to_csv(output_dir / "generalization_attack.csv", index=False, encoding="utf-8")
    
    explorer_results = pd.DataFrame(explorer_attack_rows)
    explorer_results.to_csv(output_dir / "generalization_explorer.csv", index=False, encoding="utf-8")

    



if __name__ == "__main__":
    generalizationMechanism()
          



