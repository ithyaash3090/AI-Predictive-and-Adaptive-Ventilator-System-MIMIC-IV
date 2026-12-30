"""Assign retrospective MIMIC-IV billing diagnoses to dashboard filter groups."""

# ICD-9-CM and ICD-10-CM families for conditions common in the demo cohort.
DIAGNOSIS_GROUPS = {
    "Hypertension": (("401", "402", "403", "404", "405"), ("I10", "I11", "I12", "I13", "I15", "I16")),
    "Coronary artery disease": (("4140",), ("I251", "I257", "I2581")),
    "Atrial fibrillation": (("42731",), ("I480", "I481", "I482", "I4891")),
    "Lipid disorders": (("272",), ("E78",)),
    "Diabetes": (("249", "250"), ("E08", "E09", "E10", "E11", "E13")),
    "Obesity": (("2780",), ("E66",)),
    "Anemia": (("280", "281", "282", "283", "284", "285"), ("D5", "D60", "D61", "D62", "D63", "D64")),
}

OTHER_DIAGNOSES = "Other recorded diagnoses"

# Broad display groups for the remaining ICD chapters. Some related chapters
# share a label so the filter stays usable across ICD versions.
ICD9_GROUPS = (
    (139, "Infectious and parasitic diseases"),
    (239, "Neoplasms"),
    (279, "Endocrine, metabolic and immune disorders"),
    (289, "Blood disorders"),
    (319, "Mental and behavioral disorders"),
    (389, "Nervous system and sensory disorders"),
    (459, "Circulatory diseases"),
    (519, "Respiratory diseases"),
    (579, "Digestive diseases"),
    (629, "Genitourinary diseases"),
    (679, "Pregnancy and childbirth"),
    (709, "Skin disorders"),
    (739, "Musculoskeletal disorders"),
    (759, "Congenital conditions"),
    (779, "Perinatal conditions"),
    (799, "Symptoms and abnormal findings"),
    (999, "Injury and complications"),
)

ICD10_GROUPS = {
    "A": "Infectious and parasitic diseases", "B": "Infectious and parasitic diseases",
    "C": "Neoplasms", "D": "Blood disorders",
    "E": "Endocrine, metabolic and immune disorders",
    "F": "Mental and behavioral disorders",
    "G": "Nervous system and sensory disorders", "H": "Nervous system and sensory disorders",
    "I": "Circulatory diseases", "J": "Respiratory diseases", "K": "Digestive diseases",
    "L": "Skin disorders", "M": "Musculoskeletal disorders", "N": "Genitourinary diseases",
    "O": "Pregnancy and childbirth", "P": "Perinatal conditions", "Q": "Congenital conditions",
    "R": "Symptoms and abnormal findings", "S": "Injury and complications",
    "T": "Injury and complications", "V": "External causes", "W": "External causes",
    "X": "External causes", "Y": "External causes", "Z": "History, status and other health factors",
}


def diagnosis_group(code: str, version: int) -> str:
    """Group common conditions specifically and use ICD chapters for other codes."""
    normalized = code.strip().upper().replace(".", "")
    if version in (9, 10):
        for group, prefixes in DIAGNOSIS_GROUPS.items():
            if normalized.startswith(prefixes[version - 9]):
                return group
    letter = normalized[:1]
    if version == 9:
        if letter == "V":
            return "History, status and other health factors"
        if letter == "E":
            return "External causes"
        prefix = normalized[:3]
        if len(prefix) == 3 and prefix.isdecimal():
            number = int(prefix)
            for upper, group in ICD9_GROUPS:
                if number <= upper:
                    return group
    if version == 10:
        if letter == "D" and normalized[1:3].isdecimal():
            if int(normalized[1:3]) < 50:
                return "Neoplasms"
            if int(normalized[1:3]) >= 80:
                return "Endocrine, metabolic and immune disorders"
        return ICD10_GROUPS.get(letter, OTHER_DIAGNOSES)
    return OTHER_DIAGNOSES
