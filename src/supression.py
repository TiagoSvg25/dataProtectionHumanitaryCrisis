from pathlib import Path

import databaseConfigurations
import commonPipeline 
import numpy as np
from attackerBaseline import build_pipeline, cross_validate, choose_thresholds, compute_metrics 
from diagnostic_granularity import lam_folder_name, build_cell_table, allocation_metrics
import pandas as pd

OUTPUT_DIR = databaseConfigurations.RESULTS_DIR / "Supression"
ATTACKER_DIR = databaseConfigurations.RESULTS_DIR / "AttackerBaseline"

SUPRESSED_COLUMNS = ["n_total", "n_high", "n_low", "rate"]
TARGET_COLUMN = "necessity_high"
QI_COLUMNS = list(databaseConfigurations.RISK_QI_COLUMNS)
MINORITIES = ["Minority P", "Minority R"]
SMALL_CELL = 5

def attack_supression_tables(dataset_d, supressed_cell, probabilities, threshold, qi_columns, scenario_name, lam, k_value, l):
    by_group = supressed_cell.groupby("group")
    base = {"scenario_name": scenario_name, "lam": lam, "k": k_value, "l_diversity": l}
    urgent_group = by_group["true_n_high"].sum() - by_group["sup_n_high"].sum()
    total_group = by_group["true_n_total"].sum() - by_group["sup_n_total"].sum()

    residual_tax = urgent_group / total_group

    target_dataset = dataset_d.merge(
        supressed_cell[qi_columns + ["supressed", "sup_rate", "true_n_total"]], 
        on=qi_columns, how="left", 
        validate="many_to_one"
    )
    
    if len(target_dataset) != databaseConfigurations.SAMPLE_SIZE:
        raise ValueError("Error merging the dataset")

    if target_dataset["true_n_total"].isna().any():
        raise ValueError("Some Targets were not matched to a cell")

    
    target_dataset["residual_tax"] = target_dataset["group"].map(residual_tax)
    target_dataset["probabilities"] = probabilities

    target_dataset["score_only"] = target_dataset["sup_rate"].fillna(target_dataset["residual_tax"])
    target_dataset["score_probability"] = target_dataset["sup_rate"].fillna(target_dataset["probabilities"])

    if target_dataset[["score_only", "score_probability"]].isna().any().any():
        raise ValueError("Some targets have no score")


    # compute metrics 
    results = []
    for group in ["All"] + databaseConfigurations.GROUP_ORDER:
        in_group = target_dataset

        if group != "All":
            in_group = target_dataset[target_dataset["group"] == group]

        subsets = {
            "all": in_group,
            "supressed": in_group[in_group["supressed"] == True],
            "visible": in_group[in_group["supressed"] == False],
            "n<5": in_group[in_group["true_n_total"] < SMALL_CELL],
            "n>=5": in_group[in_group["true_n_total"] >= SMALL_CELL]
        }

        for cell_size, part in subsets.items():
            if part.empty:
                continue

            f1_without_table = 0
            
            for evaluation, column in [("without_table", "probabilities"),("score_only", "score_only"),("score_probability", "score_probability")]:
                row = {
                    **base,
                    "evaluation": evaluation,
                    "group": group,
                    "cell_size": cell_size,
                    **compute_metrics(part[TARGET_COLUMN], part[column], threshold)
                }
                if evaluation == "without_table":
                    f1_without_table = row["f1"]

                row["f1_gain"] = row["f1"] - f1_without_table

        
                if evaluation in ("score_only", "score_probability"):
                    row["pct_certain"] = part[column].isin([0.0, 1.0]).mean() * 100
        
                results.append(row)

    return results


def explorer_attacker(supression_cell, scenario_name, lam, k_value, l):
    results = []

    for minority in MINORITIES:
        # cell tables
        group_cells = supression_cell[supression_cell["group"] == minority]
        real = group_cells.groupby("municipality")["true_n_total"].sum()
        visible = group_cells.groupby("municipality")["sup_n_total"].sum()

        
        total_minority = real.sum()
        visible_total = visible.sum()
        true_municipality = real.idxmax()

        # visible values
        selected_municipality = None
        pct_group_in_selected = np.nan

        if visible_total > 0:
            selected_municipality = visible.idxmax()
            pct_group_in_selected = real.loc[selected_municipality] / total_minority * 100

        results.append({
            "scenario": scenario_name,
            "lam": lam,
            "k": k_value,
            "l_diversity": l,
            "group": minority,
            "true_municipality": true_municipality,
            "selected_municipality": selected_municipality,
            "match_mun": int(selected_municipality == true_municipality),
            "pct_group_in_selected": pct_group_in_selected,
            "visible_people_pct": visible_total / total_minority * 100,
        })

    return results
    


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
    attack_rows = []
    explorer_attack_rows = []

    for scenario_name, lam in databaseConfigurations.LAMBDA_SCENARIOS.items():
        folder = lam_folder_name(lam)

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

        cells = build_cell_table(dataset_d,cell_columns)

        baseline, _ = allocation_metrics(cells, cell_columns)

        folds_path = ATTACKER_DIR / "folds" / f"folds_{folder}.csv"

        probability_result = cross_validate(dataset_aux,qi_columns,folds_path)
        best_threshold = choose_thresholds(probability_result[TARGET_COLUMN], probability_result["prob"])

        final_model = build_pipeline(qi_columns).fit(dataset_aux[qi_columns], dataset_aux[TARGET_COLUMN])


        targets = dataset_d.merge(cells[qi_columns + ["n_total", "rate"]], on=qi_columns, how="left", validate="many_to_one")
        
        if len(targets) != len(dataset_d) or targets["rate"].isna().any():
            raise ValueError("Some targets were not matched to a cell")
        
        probabilities = final_model.predict_proba(targets[qi_columns])[:, 1]        

        baseline_total_high = sum(v["n_high"] for v in baseline["by_group"].values())
        
        for k in [1] + k_values:
            for use_l in [False, True]:
                supressed_cells = supression(cells.copy(), k, use_l)
                
                attack_rows.extend(attack_supression_tables(dataset_d,supressed_cells,probabilities,best_threshold,qi_columns,scenario_name,lam,k,use_l))
                explorer_attack_rows.extend(explorer_attacker(supressed_cells, scenario_name, lam, k, use_l))
                

                for missing_policy in databaseConfigurations.MISSING_CELL_POLICY_SWEEP:
                    summary, _ = commonPipeline.supressed_allocation_metrics(supressed_cells,cell_columns,missing_policy)

                    if k == 1 and not use_l and not np.isclose(summary["urgent_helped"], baseline["urgent_helped"]):
                        raise ValueError(f"Control test failed: lam={lam}, policy={missing_policy}")

                    total_high = sum(v["n_high"] for v in summary["by_group"].values())
                    recalls = {"All": summary["urgent_helped"] / total_high}
                    recalls.update({g: v["recall"] for g, v in summary["by_group"].items()})


                    for group, recall in recalls.items():
                        part = supressed_cells if group == "All" else supressed_cells[supressed_cells["group"] == group]
                        hidden = part[part["supressed"] & (part["true_n_total"] > 0)]

                        part_total = part["true_n_total"].sum()
                        part_high = part["true_n_high"].sum()
                        hidden_total = hidden["true_n_total"].sum()
                        hidden_high = hidden["true_n_high"].sum()

                        pct_people_supressed = hidden_total / part_total * 100 if part_total > 0 else np.nan
                        pct_urgent_supressed = hidden_high / part_high * 100 if part_high > 0 else np.nan

                        if group == "All":
                            urgent = summary["urgent_helped"]
                            precision = summary["precision"]
                            base_urgent = baseline["urgent_helped"]
                            base_recall = baseline["urgent_helped"] / baseline_total_high if baseline_total_high > 0 else np.nan
                            base_precision = baseline["precision"]
                            delta_precision = precision - base_precision
        
                        else:
                            stats = summary["by_group"][group]
                            base_stats = baseline["by_group"][group]
                            urgent = stats["recall"] * stats["n_high"]
                            precision = np.nan
                            base_urgent = base_stats["recall"] * base_stats["n_high"]
                            base_recall = base_stats["recall"]
                            delta_precision = np.nan

                        rows.append({
                            "scenario": scenario_name,
                            "lam": lam,
                            "k": k,
                            "l_diversity": use_l,
                            "policy": missing_policy,
                            "group": group,
                            "supressed_cells": len(hidden),
                            "pct_people_supressed": pct_people_supressed,
                            "pct_urgent_supressed": pct_urgent_supressed,
                            "urgent_excess_pp": pct_urgent_supressed - pct_people_supressed,
                            "supressed_urgency_rate": hidden_high / hidden_total * 100 if hidden_total > 0 else np.nan,
                            "precision": precision,
                            "delta_precision": delta_precision,
                            "urgent_helped": urgent,
                            "delta_urgent_helped": urgent - base_urgent,
                            "recall": recall,
                            "delta_recall": recall - base_recall
                        })


    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "supression_results.csv", index=False, encoding="utf-8")
    print(results[(results["policy"] == "group") & (results["group"] == "All")].to_string(index=False))

    attack_results = pd.DataFrame(attack_rows)
    attack_results.to_csv(output_dir / "supression_attack.csv", index=False, encoding="utf-8")

    explorer_results = pd.DataFrame(explorer_attack_rows)
    explorer_results.to_csv(output_dir / "supression_explorer.csv", index=False, encoding="utf-8")




if __name__ == "__main__":
    supressionMechanism()
          



