import databaseConfigurations
import math
import csv
import random
import numpy as np
import pandas as pd
import os
from collections import Counter

def calculateDistribution(size):
    zone_counts = {}
    region_counts = {}
    mun_counts = {}
    rest = []
    count = 0
    

    for zone, prob in databaseConfigurations.PCT_ZONE.items():
        raw_value = round(prob * size ,10)
        base_count = int(raw_value)
        rest_res = abs(base_count - raw_value)
            
        if rest_res != 0:
            rest.append((zone,rest_res))
        
        zone_counts[zone] = base_count
        count += base_count

    if count < size:
        difference = size - count
        rest = sorted(rest, key=lambda pair: pair[1], reverse=True)

        for pair in rest:
            difference -= 1
            zone_counts[pair[0]] += 1
            if difference == 0:
                break

    count = 0
    rest = []

    for zone, regions in databaseConfigurations.PCT_REGION.items():
        for region, prob in regions.items():
            raw_value = round(prob * zone_counts[zone],10)
            base_count = int(raw_value)
            rest_res = abs(base_count - raw_value)
                        
            if rest_res != 0:
                rest.append((region,rest_res))
            
            region_counts[region] = base_count
            count += base_count

        if count < zone_counts[zone]:
            difference = zone_counts[zone] - count
            rest = sorted(rest, key=lambda pair: pair[1], reverse=True)

            for pair in rest:
                difference -= 1
                region_counts[pair[0]] += 1
                if difference == 0:
                    break

        count = 0
        rest = []

    for region, municipalities in databaseConfigurations.PCT_MUNICIPALITY_IN_REGION.items():
        for mun, prob in municipalities.items():
            raw_value = round(prob * region_counts[region],10)
            base_count = int(raw_value)
            rest_res = abs(base_count - raw_value)

            if rest_res != 0:
                rest.append((mun,rest_res))
                        
            mun_counts[mun] = base_count
            count += base_count

        if count < region_counts[region]:
            difference = region_counts[region] - count
            rest = sorted(rest, key=lambda pair: pair[1], reverse=True)

            for pair in rest:
                difference -= 1
                mun_counts[pair[0]] += 1
                if difference == 0:
                    break

        count = 0
        rest = []

    return zone_counts, region_counts, mun_counts


def calculateGroupDistribution(size,region_counts):
    group_counts = {}
    region_group_counts = {}
    rest = []
    count = 0

    for group, prob in databaseConfigurations.GROUP_SIZES.items():
        raw_value = round(prob * size ,10)
        base_count = int(raw_value)
        rest_res = abs(base_count - raw_value)
                    
        if rest_res != 0:
            rest.append((group,rest_res))

        group_counts[group] = base_count
        count += base_count
        
    if count < size:
        difference = size  - count
        rest = sorted(rest, key=lambda pair: pair[1], reverse=True)
        for pair in rest:
            difference -= 1
            group_counts[pair[0]] += 1
            if difference == 0:
                break
    
    rest = []
    count = 0
    

    for group, region in databaseConfigurations.PCT_GROUP_PER_REGION.items():
        region_group_counts[group] = {}
        for region, prob in region.items():
            raw_value = round(prob * group_counts[group] ,10)
            base_count = int(raw_value)
            rest_res = abs(base_count - raw_value)

            if rest_res != 0:
                rest.append((region,rest_res))
            
            region_group_counts[group][region] = base_count
            count += base_count

        if count < group_counts[group]:
            difference = group_counts[group] - count
            rest = sorted(rest, key=lambda pair: pair[1], reverse=True)
    
            for pair in rest:
                difference -= 1
                region_group_counts[group][pair[0]] += 1
                if difference == 0:
                    break
        
        count = 0
        rest = []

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

    assert sum(region_group_counts["Majority"].values()) == group_counts["Majority"]

    return region_group_counts


def expand_regions_counts(region_group_counts, region_to_zone):
    lines = []

    for group, region in region_group_counts.items():
        for reg_name, reg_count in region.items(): 
            zone = region_to_zone[reg_name]
            for _ in range(reg_count):
                lines.append({"macroregion": zone,"region": reg_name,"group": group})

    return lines

def attributeMunicipes(lines, mun_counts, rng):

    region_pool = {}

    for region, municipality in databaseConfigurations.PCT_MUNICIPALITY_IN_REGION.items():
        list_people = []
        for mun in municipality:
            num_people = mun_counts[mun] 
            for _ in range(num_people):
                list_people.append(mun)

        rng.shuffle(list_people)
        region_pool[region] = list_people


    for row in lines:
        row_region = row["region"]

        if len(region_pool[row_region]) != 0:
            row["municipality"] = region_pool[row_region].pop()

        else:
            raise ValueError(f"Pool empty for region: {row_region}")

    assert all (len(pool) == 0 for pool in region_pool.values())

    rng.shuffle(lines)

    for index, row in enumerate(lines, start=1): 
        row["id"] = index

    return lines

def fill_atributes(lines, rng):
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
        frontier_prob = (
            databaseConfigurations.P_NECESSITY_HIGH["Base"][row["group"]]
            + adjustments
        )
        frontier_prob = max(
            databaseConfigurations.MIN_P_URGENCY,
            min(databaseConfigurations.MAX_P_URGENCY, frontier_prob),
        )

        if u_prob < frontier_prob:
            row["necessity_high"] = 1
        else:
            row["necessity_high"] = 0


    return lines


def generateRows(n, region_to_zone, seed):
    rng = random.Random(seed)

    _, region_counts, mun_counts = calculateDistribution(n)

    region_group_counts = calculateGroupDistribution(n,region_counts)

    lines = expand_regions_counts(region_group_counts, region_to_zone)
    
    lines = attributeMunicipes(lines, mun_counts, rng)
    lines = fill_atributes(lines, rng)
    return lines

def generateDatabase():
    region_to_zone = {}

    for zone, region in databaseConfigurations.PCT_REGION.items():
        for name_r, _ in region.items():
            region_to_zone[name_r] = zone

    dataset_d = generateRows(
        databaseConfigurations.SAMPLE_SIZE,
        region_to_zone,
        databaseConfigurations.SEED
    )

    dataset_aux = generateRows(
        databaseConfigurations.ATTACKER_SAMPLE_SIZE,
        region_to_zone,
        databaseConfigurations.SEED_ATA
    )

    return dataset_d, dataset_aux


def export_datasets(dataset_d, dataset_aux, output_dir="../database"):
    os.makedirs(output_dir, exist_ok=True)

    df_d = pd.DataFrame(dataset_d, columns=databaseConfigurations.COLUMN_NAMES)
    df_aux = pd.DataFrame(dataset_aux, columns=databaseConfigurations.COLUMN_NAMES)

    df_d.to_csv(os.path.join(output_dir,"dataset_D.csv"), index=False, encoding="utf-8")
    df_aux.to_csv(os.path.join(output_dir, "dataset_Aux.csv"), index=False, encoding="utf-8")



def databaseProcedure():
    dataset_d, dataset_aux = generateDatabase()

    export_datasets(dataset_d, dataset_aux)
