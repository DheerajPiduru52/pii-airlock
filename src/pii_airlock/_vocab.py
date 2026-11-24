"""Word lists and message templates for the synthetic claims dataset.

Everything here is invented. Placeholders:
  {TYPE} or {TYPE#key}  a sensitive value (the same key reuses the same value in a message)
  [word]                a plain vocabulary word that is NOT sensitive
"""

# Names that are also ordinary English words: hard for naive detectors, easy to miss.
WORD_FIRST_NAMES = [
    "Will", "Hope", "Grace", "Rose", "Faith", "Mark", "Bill", "Pat", "Chase", "Dawn",
    "Joy", "June", "April", "Hunter", "Grant", "Summer", "Ruby", "Jack", "Rich", "Art",
]  # fmt: skip
WORD_LAST_NAMES = [
    "Brown", "Green", "White", "Black", "Young", "King", "Baker", "Cook", "Hunter", "Miller",
    "Stone", "Bush", "Strong", "Price", "Long", "Page", "Case", "Early", "Wells", "Marsh",
    "Mason", "Rivers", "Fields", "Bell", "Day",
]  # fmt: skip

MEDICAL_CONDITIONS = [
    "type 2 diabetes", "hypertension", "lumbar disc herniation", "major depressive disorder",
    "breast cancer", "asthma", "multiple sclerosis", "rheumatoid arthritis", "epilepsy",
    "chronic kidney disease", "post-traumatic stress disorder", "migraines", "sleep apnea",
    "coronary artery disease", "bipolar disorder", "HIV", "fibromyalgia", "COPD",
    "rotator cuff tear", "traumatic brain injury", "anxiety disorder", "Crohn's disease",
]  # fmt: skip

EMPLOYER_STEMS = [
    "Harbor", "Summit", "Pioneer", "Lakeview", "Redwood", "Granite", "Northgate", "Bluebird",
    "Ironwood", "Clearwater", "Maple Street", "Falcon", "Cobalt", "Evergreen", "Sterling",
]  # fmt: skip
EMPLOYER_SUFFIXES = [
    "Logistics", "Manufacturing", "Roofing", "Foods", "Construction", "Health Partners",
    "Freight", "Electric", "Staffing", "Plumbing", "Auto Group", "Dental", "Hardware",
]  # fmt: skip

EMAIL_DOMAINS = ["example.com", "mailbox.test", "claims-demo.org", "inbox.example.net"]

STREET_SUFFIXES = ["St", "Ave", "Blvd", "Rd", "Ln", "Dr", "Ct", "Way"]
STATES = ["TX", "CA", "NY", "FL", "IL", "OH", "GA", "WA", "AZ", "CO", "NC", "PA"]

PERILS = [
    "water damage", "hail damage", "windstorm", "kitchen fire", "theft", "vandalism",
    "burst pipe", "fallen tree", "rear-end collision", "hit-and-run", "roof leak", "flood",
]  # fmt: skip
COVERAGES = [
    "collision", "comprehensive", "liability", "uninsured motorist", "dwelling",
    "personal property", "loss of use", "medical payments",
]  # fmt: skip
PLAIN = {
    "peril": PERILS,
    "coverage": COVERAGES,
    "amount": ["$850", "$1,200", "$2,400", "$4,250", "$7,800", "$12,500", "$31,000"],
    "days": ["7", "10", "14", "21", "30", "45"],
    "task": [
        "Explain", "Summarize", "Write a short note about", "List the key steps for",
        "What should an adjuster check first for", "Give me talking points on",
    ],
    "tail": [
        "", " in plain language", " for a new hire", " in under 100 words",
        " as a bulleted list",
    ],
}  # fmt: skip

# Messages that contain sensitive values.
PII_TEMPLATES = [
    "Hi, I'm {PERSON}. I need to update my claim {CLAIM_ID}. My phone is {PHONE} and my email "
    "is {EMAIL}.",
    "Please verify the identity of {PERSON}, SSN {SSN}, born {DOB}, regarding policy {POLICY_ID}.",
    "Claimant {PERSON#a} (DOB {DOB}) was rear-ended downtown. Send the settlement to routing "
    "{ROUTING_NUMBER}, account {ACCOUNT_NUMBER}. Contact {PERSON#a} at {EMAIL}.",
    "Charge the [amount] deductible to card {CREDIT_CARD}. Policyholder is {PERSON}.",
    "The insured lives at {ADDRESS} and works for {EMPLOYER}. Policy {POLICY_ID}, "
    "claim {CLAIM_ID}.",
    "Summarize the medical note: {PERSON} reports ongoing {MEDICAL_CONDITION} after the "
    "accident. Claim {CLAIM_ID}.",
    "Can you draft a denial letter for {PERSON}? Their {MEDICAL_CONDITION} is listed as "
    "pre-existing. Policy {POLICY_ID}.",
    "Reissue the check to {PERSON} at {ADDRESS}. Phone on file: {PHONE}.",
    "My SSN is {SSN}, can you tell me what documents I need for a [peril] claim?",
    "Employee {PERSON} of {EMPLOYER} filed workers comp claim {CLAIM_ID} for a workplace injury;"
    "the doctor notes {MEDICAL_CONDITION}.",
    "Wire details for the payout: bank routing {ROUTING_NUMBER}; checking account "
    "{ACCOUNT_NUMBER}; beneficiary {PERSON}.",
    "Reach me at {EMAIL} or {PHONE}. Policy number {POLICY_ID}.",
    "{PERSON}, {DOB}, {SSN}",
    "Translate to Spanish: Dear {PERSON}, we received your claim {CLAIM_ID}. A representative "
    "will call {PHONE} within [days] days.",
    "Is {PERSON} covered under policy {POLICY_ID}? They were treated for {MEDICAL_CONDITION} "
    "last spring.",
    "Fraud flag: card {CREDIT_CARD} was used by {PERSON#a} and {PERSON#b}, both listed at "
    "{ADDRESS}.",
    "{PERSON} here. Lost my wallet, so my policy {POLICY_ID} and card {CREDIT_CARD} need freezing.",
    "Claim {CLAIM_ID}: adjuster note. {PERSON} states the vehicle was parked outside "
    "{EMPLOYER} when it was hit.",
    "Please set up direct deposit for {PERSON}: routing {ROUTING_NUMBER}, account "
    "{ACCOUNT_NUMBER}. Confirm by emailing {EMAIL}.",
    "Customer {PERSON} (SSN {SSN}, phone {PHONE}) disputes the [coverage] decision on claim "
    "{CLAIM_ID}.",
    "Draft a reply to {EMAIL}: we need a copy of the police report for the [peril] claim "
    "before we can pay.",
    "Update the beneficiary on policy {POLICY_ID} to {PERSON}, who lives at {ADDRESS}.",
]

# Sentences used to build long paragraphs around the templates above.
FILLER_SENTENCES = [
    "The incident happened during the evening commute and the other driver left the scene.",
    "We have been going back and forth with the repair shop for almost three weeks now.",
    "The adjuster visited the property on Tuesday and took photos of the damaged ceiling.",
    "I attached the estimate, but I am not sure it covers the full cost of replacement.",
    "Please keep the tone professional because this is going into the permanent file.",
    "There was also some smoke damage in the hallway that the first report did not mention.",
    "The tow company said the vehicle can stay on their lot for only five more days.",
    "Could you summarize the key facts so I can paste them into the case notes?",
    "The claimant has asked twice for an update and is getting frustrated with the delay.",
    "Weather records show heavy rain that night, which matches the description of the loss.",
]

# Combinatorial no-PII messages, so the dev and test splits never share identical text.
SAFE_COMPOSED = [
    "[task] [peril] claims under [coverage] coverage[tail].",
    "[task] how a [amount] [peril] loss is handled when the deductible is [amount][tail].",
    "[task] the [days]-day window for reporting a [peril] loss[tail].",
]

# Messages with nothing sensitive in them. Some contain numbers and dates on purpose.
SAFE_TEMPLATES = [
    "What is the typical turnaround time for a [peril] claim?",
    "Explain the difference between actual cash value and replacement cost coverage.",
    "Draft a polite email template asking a claimant for additional photos of the damage.",
    "Summarize the steps in a standard auto total-loss process.",
    "Does the deductible apply per incident or per year under a standard homeowners policy?",
    "The grace period for premium payment is [days] days. Mark the account as active once paid.",
    "The repair estimate came to [amount] and the deductible is $500. What is the payout?",
    "Rewrite this sentence to be clearer: the claim will be processed within [days] business "
    "days of receipt.",
    "List common reasons a [peril] claim is denied.",
    "What documents does a policyholder usually need for a [peril] claim?",
    "Loss occurred on 2024-03-14 at about 3 pm. Which peril category fits best?",
    "Summarize these coverage limits: $100,000 per person, $300,000 per accident, "
    "$50,000 property damage.",
    "Give me a checklist for a first notice of loss call about [peril].",
    "Explain subrogation to a new adjuster in plain language.",
    "How does [coverage] coverage interact with a [amount] deductible?",
    "Write three questions an adjuster should ask after a [peril] loss.",
    "Our team handled 1,240 claims last quarter and 18 percent involved [peril]. Draft a "
    "one-paragraph summary for the monthly report.",
]
