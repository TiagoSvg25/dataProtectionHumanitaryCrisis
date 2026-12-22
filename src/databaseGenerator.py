import databaseConfigurations
import math

def calculateDistribution():
    zone_counts = {}
    region_counts = {}
    mun_counts = {}
    rest = []
    count = 0
    

    for zone, prob in databaseConfigurations.PCT_ZONE.items():
        raw_value = round(prob * databaseConfigurations.SAMPLE_SIZE ,10)
        base_count = int(raw_value)
        rest_res = abs(base_count - raw_value)
            
        if rest_res != 0:
            rest.append((zone,rest_res))
        
        zone_counts[zone] = base_count
        count += base_count

    if count < databaseConfigurations.SAMPLE_SIZE :
        difference = databaseConfigurations.SAMPLE_SIZE  - count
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


def calculateGroupDistribution(region_counts):
    group_counts = {}
    region_group_counts = {}
    rest = []
    count = 0

    for group, prob in databaseConfigurations.GROUP_SIZES.items():
        raw_value = round(prob * databaseConfigurations.SAMPLE_SIZE ,10)
        base_count = int(raw_value)
        rest_res = abs(base_count - raw_value)
                    
        if rest_res != 0:
            rest.append((group,rest_res))

        group_counts[group] = base_count
        count += base_count
        
    if count < databaseConfigurations.SAMPLE_SIZE:
        difference = databaseConfigurations.SAMPLE_SIZE  - count
        rest = sorted(rest, key=lambda pair: pair[1], reverse=True)
        
        for pair in rest:
            difference -= 1
            group_counts[pair[0]] += 1
            if difference == 0:
                break

    count = 0
    res = []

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
            count = region_group_counts[group][region]
            zone = region_to_zone[region]
            for _ in range(count):
                lines.append({"zone": zone,"region": region,"group": group})

    return lines


def generateDatabase():
    region_to_zone = {}

    zone_counts, region_counts, mun_counts = calculateDistribution()
    region_group_counts = calculateGroupDistribution(region_counts)

    for zone, region in databaseConfigurations.PCT_REGION.items():
        region_to_zone[region] = zone

    expand_regions_counts(region_group_counts, region_to_zone)

    
