import re


PATHOLOGIES = {
    "Edema": [
        "pulmonary edema",
        "edema"
    ],
    "Consolidation": [
        "consolidation"
    ],
    "Effusion": [
        "pleural effusion",
        "effusion"
    ],
    "Pneumothorax": [
        "pneumothorax"
    ],
    "Cardiomegaly": [
        "cardiomegaly",
        "enlarged heart",
        "cardiac silhouette is enlarged",
        "enlarged cardiac silhouette",
        "cardiac enlargement"
    ],
    "Infiltration": [
        "infiltration"
    ],
    "Pneumonia": [
        "pneumonia"
    ],
    "Atelectasis": [
        "atelectasis",
        "atelectatic changes",
        "atelectatic"
    ]
}


NEGATION_PATTERNS = [
    r"\bno\b",
    r"\bwithout\b",
    r"\babsence of\b",
    r"\bnegative for\b",
    r"\bfree of\b",
    r"\bno evidence of\b"
]


def analyze_report(text):

    text = str(text).lower()

    sentences = re.split(r'[.!?;]', text)

    results = {}

    for pathology, keywords in PATHOLOGIES.items():

        status = "Not Mentioned"

        for sentence in sentences:

            for keyword in keywords:

                if keyword in sentence:

                    keyword_position = sentence.find(keyword)

                    preceding_text = sentence[
                        max(0, keyword_position - 60):
                        keyword_position
                    ]

                    is_negated = any(
                        re.search(pattern, preceding_text)
                        for pattern in NEGATION_PATTERNS
                    )

                    if is_negated:
                        status = "Absent"
                    else:
                        status = "Present"

        results[pathology] = status

    return results


if __name__ == "__main__":

    sample_report = """
    The cardiac silhouette and mediastinum size are within normal limits.
    There is no pulmonary edema.
    There is no focal consolidation.
    There is no evidence of pneumothorax.
    """

    results = analyze_report(sample_report)

    print("\nText Model Results")
    print("======================")

    for pathology, status in results.items():
        print(f"{pathology}: {status}")