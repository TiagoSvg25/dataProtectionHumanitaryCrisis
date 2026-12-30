import databaseConfigurations
import math
import csv
import random
import numpy as np
import pandas as pd
import os
from decimal import Decimal
from collections import Counter
from pathlib import Path
import json

def largest_remainder(total, probs):
    prob_decimal = {}

    for k, p in probs.items():
        prob_decimal[k] = Decimal(str(p))
    
    for p in prob_decimal.values():
        if p < 0:
            raise ValueError(f"Negative probability in {probs}")

    prob_sum = sum(prob_decimal.values(), Decimal("0"))

    if abs(prob_sum - Decimal("1")) > Decimal("1e-9"):
        raise ValueError(f"Probabilities must sum to 1, got {prob_sum}")

    exact_values = {}
    counts = {}
    remainders = {}

    for k, p in prob_decimal.items():
        exact_values[k] = Decimal(total) * p

    for k, value in exact_values.items():
        counts[k] = int(value)

    for k in counts.keys():
        remainders[k] = exact_values[k] - counts[k]

    missing = total - sum(counts.values())

    if missing < 0 or missing > len(counts):
        raise ValueError(f"Invalid remainder difference: {missing} for total={total}")

    order = sorted(exact_values.keys(), key=lambda k: (-remainders[k], k))

    for k in order[:missing]:
        counts[k] += 1

    return counts
    
    
def calculateDistribution(size):
    zone_counts = largest_remainder(size, databaseConfigurations.PCT_ZONE)
    region_counts = {}
    mun_counts = {}

    for zone, regions in databaseConfigurations.PCT_REGION.items():
        region_counts.update(largest_remainder(zone_counts[zone], regions))


    for region, municipalities in databaseConfigurations.PCT_MUNICIPALITY_IN_REGION.items():
        mun_counts.update(largest_remainder(region_counts[region], municipalities))


    return zone_counts, region_counts, mun_counts

def calculateGroupDistribution(size,region_counts):
    group_counts = largest_remainder(size, databaseConfigurations.GROUP_SIZES)
    region_group_counts = {}
    rest = []
    count = 0

    for group, region_probs in databaseConfigurations.PCT_GROUP_PER_REGION.items():
        region_group_counts[group] = largest_remainder(group_counts[group], region_probs)
    
    region_group_counts["Majority"] = {}

    for region, region_count in region_counts.items():
        others_total = sum(
            region_group_counts[group][region]
            for group in databaseConfigurations.PCT_GROUP_PER_REGION
        )

        majority_count = region_count - others_total

        if majority_count <= 0:
            raise ValueError(
                f"Invalid majority in {region}: {majority_count} "
                f"(total={region_count}, others={others_total})"
            )

        region_group_counts["Majority"][region] = majority_count

    majority_sum = sum(region_group_counts["Majority"].values())

    if majority_sum != group_counts["Majority"]:
        raise ValueError(
            f"Majority sum mismatch: {majority_sum} != {group_counts["Majority"]}"
        )

    return region_group_counts


def expand_regions_counts(region_group_counts, region_to_zone):
    lines = []

    for group, region in region_group_counts.items():
        for reg_name, reg_count in region.items(): 
            zone = region_to_zone[reg_name]
            for _ in range(reg_count):
                lines.append({"macroregion": zone,"region": reg_name,"group": group})

    return lines

def attributeMunicipes(lines, region_group_counts, mun_counts, lam, rng, id_prefix):
    lam_dec = Decimal(str(lam))

    if not (Decimal("0") <= lam_dec <= Decimal("1")):
        raise ValueError(f"lam must be in [0,1], got {lam}")

    focus_pool = {}

    remaining_mun_counts = {}

    for region, muns in databaseConfigurations.PCT_MUNICIPALITY_IN_REGION.items():
        remaining_mun_counts[region] = {}
        for mun in muns:
            remaining_mun_counts[region][mun] = mun_counts[mun]


    for group, region_map in databaseConfigurations.FOCUS_MUNICIPALITY.items():
        for region, focus_mun in region_map.items():
            base_probs = databaseConfigurations.PCT_MUNICIPALITY_IN_REGION[region]

            if focus_mun not in base_probs:
                raise ValueError(f"Invalid focus on municipality {focus_mun} in {region}")

            mixed_probs = {}

            for mun, prob in base_probs.items():
                mixed_probs[mun] = (Decimal("1") - lam_dec) * Decimal(str(prob)) + (lam_dec if mun == focus_mun else Decimal("0"))

            alloc = largest_remainder(region_group_counts[group][region],mixed_probs)    

            pool = []

            for mun, num_people in alloc.items():
                remaining_mun_counts[region][mun] -= num_people
                if remaining_mun_counts[region][mun] < 0:
                    raise ValueError(
                        f"Concentration lam={lam} exceeds capacity in {region}/{mun}"
                    )
                pool.extend([mun] * num_people)

            rng.shuffle(pool)
            focus_pool[(group, region)] = pool

    region_pool = {}

    for region, mun_map in remaining_mun_counts.items():
        list_people = []
        for mun, num_people in mun_map.items():
            list_people.extend([mun] * num_people)

        rng.shuffle(list_people)
        region_pool[region] = list_people

    for row in lines:
        key = (row["group"], row["region"])

        pool = region_pool[row["region"]]

        if key in focus_pool:
            pool = focus_pool[key]


        if len(pool) != 0:
            row["municipality"] = pool.pop()
        else:
            raise ValueError(f"Pool empty for region: {key}")


    if any(len(pool) != 0 for pool in focus_pool.values()):
        raise ValueError("Leftover entries in focus_pools")
    if any(len(pool) != 0 for pool in region_pool.values()):
        raise ValueError("Leftover entries in region_pool")

    rng.shuffle(lines)

    width = max(5, len(str(len(lines))))
    for index, row in enumerate(lines, start=1):
        row["id"] = f"{id_prefix}_{index:0{width}d}"

    return lines

def fill_atributes(lines, rng):
    n_clipped_low = 0
    n_clipped_high = 0

    for row in lines:
        #gender
        prob = rng.random()
        if prob < databaseConfigurations.PCT_GENDER["F"]:
            row["gender"]  = "F"
        else:
            row["gender"] = "M"

        #age_group
        age_probs = databaseConfigurations.AGE_GROUP[row["group"]]
        prob = rng.random()
        if prob < age_probs["Child"]:
            row["age_group"] = "Child"
        elif prob < age_probs["Child"] + age_probs["Adult"]:
            row["age_group"] = "Adult"
        else:
            row["age_group"] = "Elder"


        #shelter
        u_prob = rng.random()
        frontier_prob = databaseConfigurations.P_SHELTER_PRECARIOUS["Base"][row["group"]] + databaseConfigurations.P_SHELTER_PRECARIOUS["Region_adjustment"][row["region"]]
        if u_prob < frontier_prob:
            row["shelter"] = "Precarious"
        else:
            row["shelter"] = "Stable"


        #document_status
        u_prob = rng.random()
        frontier_prob = databaseConfigurations.P_DOCUMENT_UNREGISTERED["Base"][row["group"]] + databaseConfigurations.P_DOCUMENT_UNREGISTERED["Region_adjustment"][row["region"]]
        if u_prob < frontier_prob:
            row["document_status"] = "Unregistered"
        else:
            row["document_status"] = "Registered"

        #necessity
        adjustments = (
            databaseConfigurations.P_NECESSITY_HIGH["Region_adjustment"][row["region"]]
            + databaseConfigurations.P_NECESSITY_HIGH["Shelter_adjustment"][row["shelter"]]
            + databaseConfigurations.P_NECESSITY_HIGH["Document_adjustment"][row["document_status"]]
            + databaseConfigurations.P_NECESSITY_HIGH["Age_adjustment"][row["age_group"]]
            + databaseConfigurations.P_NECESSITY_HIGH["Gender_adjustment"][row["gender"]]
        )
        u_prob = rng.random()
        raw_prob = (
            databaseConfigurations.P_NECESSITY_HIGH["Base"][row["group"]]
            + adjustments
        )

        if raw_prob < databaseConfigurations.MIN_P_URGENCY:
            n_clipped_low += 1
            frontier_prob = databaseConfigurations.MIN_P_URGENCY

        elif raw_prob > databaseConfigurations.MAX_P_URGENCY:
            n_clipped_high += 1
            frontier_prob = databaseConfigurations.MAX_P_URGENCY

        else:
            frontier_prob = raw_prob
        
        if u_prob < frontier_prob:
            row["necessity_high"] = 1
        else:
            row["necessity_high"] = 0


    return lines, {
        "n_urgency_clipped_low": n_clipped_low,
        "n_urgency_clipped_high": n_clipped_high
    }

def building_region_zone():
    region_to_zone = {}
    
    for zone, region in databaseConfigurations.PCT_REGION.items():
            for name_r, _ in region.items():
                if name_r in region_to_zone:
                    raise ValueError(f"Duplicate region in {name_r} in PCT_REGION")
                region_to_zone[name_r] = zone
    return region_to_zone

def generatePopulation(population_size, seed, lam_pop, prefix):
    rng = random.Random(seed)

    region_to_zone = building_region_zone()

    zone_counts, region_counts, mun_counts = calculateDistribution(population_size)
    
    region_group_counts = calculateGroupDistribution(population_size,region_counts)

    lines = expand_regions_counts(region_group_counts, region_to_zone)

    lines = attributeMunicipes(lines, region_group_counts, mun_counts, lam_pop, rng, prefix)

    lines, clip_stats = fill_atributes(lines, rng)

    df = pd.DataFrame(lines, columns=databaseConfigurations.COLUMN_NAMES)

    metadata = {
        "id_prefix": prefix,
        "sample_size": population_size,
        "seed": seed,
        "lam": float(lam_pop),
        "focus_municipalities": databaseConfigurations.FOCUS_MUNICIPALITY,
        "expected_zone_counts": zone_counts,
        "expected_region_counts": region_counts,
        "expected_municipality_counts": mun_counts,
        "expected_region_group_counts": region_group_counts,
        **clip_stats
    }

    return df, metadata


def export_datasets(dataset_d, metadata_d, dataset_at, metadata_at, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_d.to_csv(output_dir / "dataset_d.csv", index=False, encoding="utf-8")
    dataset_at.to_csv(output_dir / "dataset_at.csv", index=False, encoding="utf-8")

    with (output_dir / "dataset_d_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata_d, f, indent=2, ensure_ascii=False)

    with (output_dir / "dataset_at_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata_at, f, indent=2, ensure_ascii=False)
                


def lam_folder_name(lam):
    return f"lam_{lam:.1f}".replace(".", "_")

def databaseProcedure(output_root=None):
    base_directory = (
        databaseConfigurations.DATA_DIR
        if output_root is None
        else Path(output_root)
    ) 
    
    if output_root is None:
        base_directory = databaseConfigurations.DATA_DIR

    for scenario_name, lam in databaseConfigurations.LAMBDA_SCENARIOS.items():
        scenario_dir = base_directory / lam_folder_name(lam) 

        df_d, meta_d = generatePopulation(
            population_size=databaseConfigurations.SAMPLE_SIZE,
            seed=databaseConfigurations.SEED,
            lam_pop=lam,
            prefix=databaseConfigurations.ID_PREFIX_POP
        )

        df_at, meta_at = generatePopulation(
            population_size=databaseConfigurations.ATTACKER_SAMPLE_SIZE,
            seed=databaseConfigurations.SEED_ATA,
            lam_pop=lam,
            prefix=databaseConfigurations.ID_PREFIX_AT
        )

        meta_d["scenario"] = scenario_name
        meta_at["scenario"] = scenario_name

        export_datasets(df_d, meta_d, df_at, meta_at, scenario_dir)


if __name__ == "__main__":
    databaseProcedure()