SECTIONS = {
    -1: "Unknown",
    0:  "Chief Complaint",
    1:  "Medical History",
    2:  "Clinical Findings",
    3:  "Treatment Plan",
    4:  "Patient Education"
}

THRESHOLD_PREDICTION = 0.3

RULE_KEYWORDS = {
    "Chief Complaint": ["complaint", "symptom", "discomfort"],
    "Medical History": ["history", "previous", "allergy", "chronic", "medication"],
    "Clinical Findings": ["exam revealed", "found", "noted", "radiograph", "observed"],
    "Treatment Plan": ["plan includes", "treatment", "procedure", "recommend", "prescribe"],
    "Patient Education": ["advised", "informed", "education", "instructed", "counseled"]
}
