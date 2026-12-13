"""Regions, injury classes, ground-truth codes and the Final Score body areas."""


REGIONS = ["Head", "Torso-Front", "Torso-Back", "Arm-Right", "Arm-Left", "Leg-Right", "Leg-Left"]
CLASSES = ["None", "Open", "Closed", "Burn", "Amputation"]
INJURY_SET = set(CLASSES)
INJURED = {"Open", "Closed", "Burn", "Amputation"}
NOT_ASSESSABLE = "not_assessable"
# tie-break order of the vote only (the more severe label wins a tie)
SEVERITY = ["None", "Closed", "Burn", "Open", "Amputation"]
ASSESSABLE_VIS = {"visible", "partial"}
PARTIAL_NONE_WEIGHT = 0.5

# ground-truth CSV: one integer column per region, 0=amputation 1=open 2=closed 3=burn 4=none
INJURY_TO_CODE = {"Amputation": 0, "Open": 1, "Closed": 2, "Burn": 3, "None": 4}
CODE_TO_INJURY = {v: k for k, v in INJURY_TO_CODE.items()}
INJURY_ORDER = [0, 1, 2, 3, 4]
REGION_TO_GT_COL = {
    "Head": "trauma_head", "Torso-Front": "trauma_torso_front",
    "Torso-Back": "trauma_torso_back", "Arm-Right": "trauma_arm_right",
    "Arm-Left": "trauma_arm_left", "Leg-Right": "trauma_leg_right",
    "Leg-Left": "trauma_leg_left",
}
LATERAL_PAIRS = [("Arm-Right", "Arm-Left"), ("Leg-Right", "Leg-Left")]
NON_LATERAL = ["Head", "Torso-Front", "Torso-Back"]
# Final Score areas: left/right (and front/back) of one area are interchangeable
AREAS = [("Head",), ("Torso-Front", "Torso-Back"),
         ("Arm-Right", "Arm-Left"), ("Leg-Right", "Leg-Left")]
