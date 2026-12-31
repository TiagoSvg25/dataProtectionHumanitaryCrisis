import os
from pathlib import Path
""" Dataset Configurations """
# ---- PATHS -----
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "database"
RESULTS_DIR = PROJECT_ROOT / "experimentResults"

# seeds

SEED = 5
SEED_ATA = 10
NOISE_SEED = 15
ATTACKER_MODEL_SEED = 20

#---------------

# Extra

SEED_FOLD = 44
N_FOLDS = 5
# -----------

SAMPLE_SIZE = 15000
ATTACKER_SAMPLE_SIZE = 3500

HUMANITARIAN_BUDGET = 3200
BUDGET_UNIT = "people_served"
BUDGET_SWEEP = [1600, 3200, 4800]

ID_PREFIX_POP = "D"
ID_PREFIX_AT = "AUX"

LARGEST_REMAINDER_TIEBREAK = "alphabetical"  
CLIP_URGENCY_PROB = True 
GROUP_ORDER = ["Majority", "Intermediary", "Minority P", "Minority R"]

ENABLE_SECONDARY_SUPPRESSION = False

COLUMN_NAMES = [
    'id','macroregion', 'region', 'municipality', 'group', 'age_group', 'gender', 'shelter', 'document_status', 'necessity_high'
]


CELL_COLUMNS = ["macroregion", "region", "municipality", "group", "age_group", "shelter", "document_status"]
RISK_QI_COLUMNS = ["municipality", "group", "age_group", "shelter", "document_status"]

SHELTER = ["Precarious", "Stable"]

DOCUMENT_STATUS = ["Registered", "Unregistered"]

MIN_P_URGENCY = 0.05 
MAX_P_URGENCY = 0.90

# Groups Sizes
GROUP_SIZES = {
    "Majority" : 0.65,
    "Intermediary": 0.25,
    "Minority P": 0.08,
    "Minority R": 0.02
}

# Hierarchy geographic locations: macroregion -> region -> municipality

PCT_ZONE = {
    "A": 0.61,
    "B": 0.39
}

PCT_REGION = {
    "A": {
        "R1": 0.645,
        "R2": 0.355
    },
    "B": {
        "R3": 0.598,
        "R4": 0.402
    }
}

PCT_MUNICIPALITY_IN_REGION = {
    "R1": {
        "M1": 0.34,
        "M2": 0.36,
        "M3": 0.30
    },
    "R2": {
        "M4": 0.085,
        "M5": 0.255,
        "M6": 0.483,
        "M7": 0.177
    },
    "R3":{
        "M8": 0.314,
        "M9": 0.156,
        "M10": 0.53
    },
    "R4":{
        "M11": 0.366,
        "M12": 0.634
    }
}



# Gender
PCT_GENDER = {
    "F": 0.52,
    "M": 0.48
}

# age group 
AGE_GROUP = {
    "Majority": {
        "Child": 0.42,
        "Adult": 0.49,
        "Elder": 0.09
    },
    "Intermediary": {
        "Child": 0.47,
        "Adult": 0.46,
        "Elder": 0.07
    },
    "Minority P": {
        "Child": 0.50,
        "Adult": 0.43,
        "Elder": 0.07
    },
    "Minority R": {
        "Child": 0.55,
        "Adult": 0.37,
        "Elder": 0.08
    }
}

# distribution of group by region

PCT_GROUP_PER_REGION = {
    "Intermediary": {
        "R1": 0.54,
        "R2": 0.22,
        "R3": 0.16,
        "R4": 0.08
    },
    "Minority P": {
        "R1": 0.10, 
        "R2": 0.25,
        "R3": 0.53,
        "R4": 0.12
    },
    "Minority R": {
        "R1": 0.10,
        "R2": 0.10,
        "R3": 0.65,
        "R4": 0.15
    }
}


LAMBDA_SCENARIOS = {
    "dispersed": 0.0,
    "concentrated": 0.6
}

FOCUS_MUNICIPALITY = {
    "Minority P": {"R3": "M10"},
    "Minority R": {"R3": "M8"}
}

# distribution of type shelter 
P_SHELTER_PRECARIOUS = {
    "Base": {
        "Majority": 0.25,
        "Intermediary": 0.40,
        "Minority P": 0.57,
        "Minority R": 0.67
    },
    "Region_adjustment": {
        "R1": -0.05,
        "R2": -0.02,
        "R3": 0.10,
        "R4": 0.05
    }
}

P_DOCUMENT_UNREGISTERED = {
    "Base": {
        "Majority": 0.08,
        "Intermediary": 0.20,
        "Minority P": 0.32,
        "Minority R": 0.48
    },
    "Region_adjustment": {
        "R1": -0.03,
        "R2": 0.0,
        "R3": 0.07,
        "R4": 0.03
    }
}

P_NECESSITY_HIGH = {
    "Base": {
        "Majority": 0.15,
        "Intermediary": 0.24,
        "Minority P": 0.33,
        "Minority R": 0.42
    },
    "Shelter_adjustment":{
        "Precarious": 0.20,
        "Stable": 0.0
    },
    "Document_adjustment": {
        "Unregistered": 0.10,
        "Registered": 0.0
    },
    "Age_adjustment":{
        "Child": 0.08,
        "Adult": 0.0,
        "Elder": 0.15
    },
    "Region_adjustment": {
        "R1": -0.05,
        "R2": -0.01,
        "R3": 0.10,
        "R4": 0.05
    },
    "Gender_adjustment": {
        "F": 0.04,
        "M": 0.0
    }
}



# ------ Mechanisms of supression ------

K_VALUES = [2,3,5,10,15,25,50]

L_DIVERSITY = 2

GENERALIZATION_LEVELS = {
    "L0_base": [
        "macroregion", "region", "municipality", "group", "age_group", "shelter", "document_status"
    ],
    "L1_region": [
        "macroregion", "region", "group", "age_group", "shelter", "document_status"
    ],
    "L2_macro": [
        "macroregion", "group", "age_group", "shelter", "document_status"
    ],
    "L3_region_no_age":
    [
        "macroregion", "region", "group", "shelter", "document_status"
    ],
    "L4_macro_no_age":
    [
        "macroregion", "group", "shelter", "document_status"
    ],
    "L5_group_only":
    [
        "group"
    ]
}


DP_MECHANISM = "laplace_parallel_histogram"
EPSILON_GRID = [0.05, 0.10, 0.25, 0.5, 1.0, 2.0, 5.0]
DP_CLIP_NEGATIVE_TO_ZERO = True

NOISE_REPETITIONS = 25

DECISION_RULE_PRIMARY = "rate"
PRIORITY_WEIGHT_GRID = [0.0,0.25,0.5, 0.75, 0.9, 1.0]
TIE_BREAK_RULE = "released_n_high_desc_then_key_asc"

BOUNDARY_ALLOCATION = "fractional"  
MISSING_CELL_POLICY = "group" 
MISSING_CELL_POLICY_SWEEP = ["zero", "global", "group"]

ATTACKER_SIZE_SWEEP = [1000, 3500, 7500]
ATTACKER_ALIGN_LAMBDA = True
ATTACKER_MODEL_REPEATS = 5


SUMMARY_STATS = ["mean", "median", "std", "q25", "q75"]
