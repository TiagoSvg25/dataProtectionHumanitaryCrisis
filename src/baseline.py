import json
from pathlib import Path

import numpy as np
import commonPipeline
import databaseConfigurations
from databaseGenerator import lam_folder_name
from diagnostic_granularity import build_cell_table, cellMetrics, allocation_metrics

OUTPUT_DIR = Path("./experimentResults/Baseline")

def baseline(data_root=None, output_root=None):
    base_data_dir = databaseConfigurations.DATA_DIR if data_root is None else Path(data_root)
    base_output_dir = OUTPUT_DIR if output_root is None else Path(output_root)

    cell_columns = list(databaseConfigurations.CELL_COLUMNS)
    qi_columns = list(databaseConfigurations.RISK_QI_COLUMNS)

    for scenario_name, lam in databaseConfigurations.LAMBDA_SCENARIOS.items():
        folder = lam_folder_name(lam)
        scenario_out_dir = base_output_dir / folder

        dataset_d = commonPipeline.load_and_validate_dataset(
            base_data_dir / folder / "dataset_d.csv",
            size=databaseConfigurations.SAMPLE_SIZE,
            lam=lam,
            id_prefix=databaseConfigurations.ID_PREFIX_POP,
        )

        baseline_cell = build_cell_table(dataset_d, cell_columns)

        baseline_metrics = cellMetrics(baseline_cell,dataset_d,qi_columns)



        baseline_allocation_metrics, baseline_ordered_cell = allocation_metrics(baseline_cell,cell_columns)

        cut_rate = baseline_ordered_cell.loc[baseline_ordered_cell["allocated"] > 0, "rate"].iloc[-1]
        tied_cells = int(np.isclose(baseline_ordered_cell["rate"], cut_rate).sum())

        scenario_out_dir.mkdir(parents=True, exist_ok=True)

        baseline_ordered_cell.to_csv(
            scenario_out_dir / "baseline_ordered_cells.csv", index=False, encoding="utf-8"
        )

        summary = {
            "scenario": scenario_name,
            "lam": float(lam),
            "cut_rate": float(cut_rate),
            "cells_at_cut_rate": tied_cells, 
            "cell_metrics": baseline_metrics,
            "allocation_metrics": baseline_allocation_metrics,
        }

        with (scenario_out_dir / "baseline_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(
                summary,
                f,
                indent=2,
                ensure_ascii=False,
                default=lambda x: x.item() if hasattr(x, "item") else x,
            )

        
        nan_count = int(baseline_ordered_cell[["urgent_helped", "false_alarms"]].isna().sum().sum())

        print(f"[{scenario_name} | lam={lam}]")
        print("grid:", baseline_metrics["grid"])
        print(f"cut rate: {cut_rate:.4f} | tied cells: {tied_cells} | NaN: {nan_count}")
        print(baseline_allocation_metrics)


if __name__ == "__main__":
    baseline()

