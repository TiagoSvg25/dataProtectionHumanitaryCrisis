from pathlib import Path

import databaseConfigurations
import commonPipeline 
import numpy as np
from attackerBaseline import build_pipeline, cross_validate, choose_thresholds, compute_metrics 
from diagnostic_granularity import lam_folder_name, build_cell_table, allocation_metrics
import pandas as pd

OUTPUT_DIR = databaseConfigurations.RESULTS_DIR / "Supression"
SUPRESSED_COLUMNS = ["n_total", "n_high", "n_low", "rate"]

def attack_supression_tables():
    return


def supression(baseline_cells, k_value, l_diversity=False):
    supress_cell = baseline_cells.copy()
    supress_cell["supressed"] = False

    #creating columns

    for col in SUPRESSED_COLUMNS:
        supress_cell[f"true_{col}"] = supress_cell[col]
        supress_cell[f"sup_{col}"] = supress_cell[col].astype(float)


    supress_cell = supress_cell.drop(columns=SUPRESSED_COLUMNS, axis=1)


    supress_cell.loc[supress_cell["true_n_total"] < k_value, 'supressed'] = True

    if l_diversity:
        supress_cell.loc[((supress_cell["true_rate"] == 1 )| (supress_cell["true_rate"] == 0)), "supressed"] = True 

    supress_cell.loc[supress_cell["supressed"] == True, ["sup_n_total","sup_n_high","sup_n_low","sup_rate"]] = np.nan

    true_n_total = supress_cell["true_n_total"].sum()
    
    if true_n_total != databaseConfigurations.SAMPLE_SIZE:
        raise ValueError("Error executing supression mechanism")

    return supress_cell

def supressionMechanism(data_root=None, output_root=None):
    base_data_dir = databaseConfigurations.DATA_DIR if data_root is None else Path(data_root)
    output_dir = OUTPUT_DIR if output_root is None else Path(output_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    cell_columns = list(databaseConfigurations.CELL_COLUMNS)
    qi_columns = list(databaseConfigurations.RISK_QI_COLUMNS)
    k_values = list(databaseConfigurations.K_VALUES)
    rows = []
    
    for scenario_name, lam in databaseConfigurations.LAMBDA_SCENARIOS.items():
        folder = lam_folder_name(lam)

        dataset_d = commonPipeline.load_and_validate_dataset(
                base_data_dir / folder / "dataset_d.csv",
                size=databaseConfigurations.SAMPLE_SIZE,
                lam=lam,
                id_prefix=databaseConfigurations.ID_PREFIX_POP,
        )

        cells = build_cell_table(dataset_d,cell_columns)

        baseline, _ = allocation_metrics(cells, cell_columns)
        
        for k in [1] + k_values:
            for use_l in [False, True]:
                supressed_cells = supression(cells.copy(), k, use_l)

                for missing_policy in databaseConfigurations.MISSING_CELL_POLICY_SWEEP:
                    summary, _ = commonPipeline.supressed_allocation_metrics(supressed_cells,cell_columns,missing_policy)

                    if k == 1 and not use_l and not np.isclose(summary["urgent_helped"], baseline["urgent_helped"]):
                        raise ValueError(f"Control test failed: lam={lam}, policy={missing_policy}")

                    total_high = sum(v["n_high"] for v in summary["by_group"].values())
                    recalls = {"All": summary["urgent_helped"] / total_high}
                    recalls.update({g: v["recall"] for g, v in summary["by_group"].items()})


                    for group, recall in recalls.items():
                        part = supressed_cells if group == "All" else supressed_cells[supressed_cells["group"] == group]
                        hidden = part[part["supressed"]]

                        rows.append({
                            "scenario": scenario_name,
                            "lam": lam,
                            "k": k,
                            "l_diversity": use_l,
                            "policy": missing_policy,
                            "group": group,
                            "supressed_cells": len(hidden),
                            "pct_people_supressed": hidden["true_n_total"].sum() / part["true_n_total"].sum() * 100,
                            "precision": summary["precision"],
                            "urgent_helped": summary["urgent_helped"],
                            "recall": recall
                        })


    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "supression_results.csv", index=False, encoding="utf-8")
    print(results[(results["policy"] == "group") & (results["group"] == "All")].to_string(index=False))




if __name__ == "__main__":
    supressionMechanism()
          



