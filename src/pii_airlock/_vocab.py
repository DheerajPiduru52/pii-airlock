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
    # Dates that are NOT dates of birth (hard negatives for a date rule).
    "date": ["2024-03-14", "2025-11-02", "06/18/2024", "9/5/23", "2023-01-30", "12/01/2025"],
    "ticket": ["INC-204417", "INC-118820", "REQ-55021", "INC-730164", "REQ-90312"],
}  # fmt: skip

# Messages that contain sensitive values. A third of them is held out for the test split
# only: see HELD_OUT_PII at the bottom of this file before adding or moving a template.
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
    "Employee {PERSON} of {EMPLOYER} filed workers comp claim {CLAIM_ID} for a workplace "
    "injury; the doctor notes {MEDICAL_CONDITION}.",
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
    # -- added in the phase 1 follow-up --
    "Name: {PERSON}\nDOB: {DOB}\nSSN: {SSN}\nPhone: {PHONE}",
    "FNOL intake. Caller: {PERSON}. Callback number {PHONE}. Loss type: [peril]. Policy on "
    "file: {POLICY_ID}.",
    "Can you check why the payment to account {ACCOUNT_NUMBER} (routing {ROUTING_NUMBER}) "
    "bounced? It was for claim {CLAIM_ID}.",
    "The claimant's physician confirmed a diagnosis of {MEDICAL_CONDITION}. Does that change "
    "the reserve on {CLAIM_ID}?",
    "Rewrite this more politely: '{PERSON}, your claim {CLAIM_ID} is denied because you did "
    "not disclose {MEDICAL_CONDITION}.'",
    "Mail the proof-of-loss form to {ADDRESS}. Attention: {PERSON}.",
    "I work at {EMPLOYER} and my group policy is {POLICY_ID}. Who do I call about a [peril] claim?",
    "The card in the dispute is {CREDIT_CARD}; cardholder {PERSON}, billing address {ADDRESS}.",
    "Verify before release: date of birth {DOB}, last known address {ADDRESS}, email {EMAIL}.",
    "Subject: Claim {CLAIM_ID} follow-up. Hello, this is {PERSON} from {EMPLOYER}. Please "
    "call me back on {PHONE}.",
    "Refund [amount] to {CREDIT_CARD} and send the receipt to {EMAIL}.",
    "Are we allowed to tell the body shop that {PERSON} has {MEDICAL_CONDITION}? Claim {CLAIM_ID}.",
    "New payee setup: {PERSON}, tax ID {SSN}, routing {ROUTING_NUMBER}, account {ACCOUNT_NUMBER}.",
    "Text from the insured: 'its {PERSON}, new number is {PHONE}, pls update policy {POLICY_ID}'",
    "Compare the two statements on {CLAIM_ID}. Driver {PERSON#a} says the light was green; "
    "witness {PERSON#b} of {EMPLOYER} disagrees.",
    "Born {DOB}. Social {SSN}. That is all the caller gave before hanging up; can you find "
    "the policy?",
    "Write a condolence note to the family of {PERSON}, who passed away from "
    "{MEDICAL_CONDITION}. Life policy {POLICY_ID}.",
    "Escalation: {EMAIL} has emailed six times about claim {CLAIM_ID}. Draft a calm reply.",
    "Garnishment order received for {PERSON}, employer {EMPLOYER}, SSN {SSN}. What are the "
    "next steps?",
    "Is {ADDRESS} in a flood zone? The owner, {PERSON}, wants to add [coverage] coverage.",
    "ACH return on {ACCOUNT_NUMBER}. Ask {PERSON} to confirm the routing number "
    "{ROUTING_NUMBER} by phone at {PHONE}.",
    "Pre-authorization request: member {PERSON}, DOB {DOB}, diagnosis {MEDICAL_CONDITION}, "
    "employer plan {EMPLOYER}.",
    "Two policies, {POLICY_ID#a} and {POLICY_ID#b}, list the same address: {ADDRESS}. Is "
    "that a duplicate?",
    "The autopay card {CREDIT_CARD} was declined. Email {EMAIL} and ask for a new payment method.",
    "Notes from the call: she gave her date of birth as {DOB} and said her email changed to "
    "{EMAIL}.",
    "{PERSON} | {PHONE} | {EMAIL} | {ADDRESS}",
]

# Sentences used to build long paragraphs around the templates above (also split by thirds).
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
    "A contractor quoted the roof work, but the quote expires at the end of the month.",
    "Nobody was hurt, although the passenger was shaken and went home early.",
    "The supervisor wants this resolved before the quarterly audit begins.",
    "I have the photos and the receipts in one folder if you need them.",
    "The first adjuster left the company, so the notes on this file are incomplete.",
]

# Messages with nothing sensitive in them. Some contain numbers, dates and reference codes on
# purpose. Every template has enough variety that dev and test never share identical text.
SAFE_TEMPLATES = [
    "What is the typical turnaround time for a [peril] claim[tail]?",
    "Explain the difference between actual cash value and replacement cost for [coverage] "
    "coverage[tail].",
    "Draft a polite email template asking a claimant for additional photos after a [peril] "
    "loss[tail].",
    "Summarize the steps in a standard [coverage] total-loss process[tail].",
    "Does the [amount] deductible apply per incident or per year under [coverage] coverage?",
    "The grace period for premium payment is [days] days. Mark the account as active once "
    "the [amount] premium is paid.",
    "The repair estimate came to [amount] and the deductible is [amount]. What is the payout?",
    "Rewrite this sentence to be clearer: the [peril] claim will be processed within [days] "
    "business days of receipt.",
    "List common reasons a [peril] claim is denied[tail].",
    "What documents does a policyholder usually need for a [peril] claim under [coverage] "
    "coverage?",
    "Loss occurred on [date] at about 3 pm. Which peril category fits a [peril] report best?",
    "Summarize these coverage limits: $100,000 per person, $300,000 per accident, [amount] "
    "[coverage].",
    "Give me a checklist for a first notice of loss call about [peril][tail].",
    "Explain subrogation after a [peril] loss to a new adjuster[tail].",
    "How does [coverage] coverage interact with a [amount] deductible on a [peril] claim?",
    "Write three questions an adjuster should ask after a [peril] loss[tail].",
    "Our team handled 1,240 claims last quarter and [days] percent involved [peril]. Draft a "
    "one-paragraph summary for the monthly report.",
    "[task] [peril] claims under [coverage] coverage[tail].",
    "[task] how a [amount] [peril] loss is handled when the deductible is [amount][tail].",
    "[task] the [days]-day window for reporting a [peril] loss[tail].",
    "The policy renews on [date]. Draft a reminder about reviewing [coverage] limits[tail].",
    "Internal ticket [ticket]: a customer asks whether [peril] is covered under [coverage]. "
    "Draft an answer.",
    "A storm on [date] produced [days] new [peril] claims. Suggest a triage order.",
    "Convert this to a friendlier tone: your [coverage] claim cannot be paid until the "
    "[amount] deductible is met.",
]

# Templates reserved for the test split only (indices into the lists above). Dev never sees
# them. They were drawn once, before any detector existed, by dataset.draw_held_out() with
# seed 20260101: a random third, redrawn until every entity type had 25-45% of its templates
# held out (the PII draw was accepted on attempt 231; the other two on attempt 0). They are
# frozen here so that adding a template cannot silently move others between dev and test.
# A test fails if these lists stop matching that draw; re-freeze them deliberately if so.
HELD_OUT_PII = frozenset({2, 3, 5, 6, 11, 12, 17, 22, 27, 32, 33, 36, 39, 41, 42, 44})
HELD_OUT_SAFE = frozenset({4, 5, 9, 11, 13, 14, 18, 23})
HELD_OUT_FILLER = frozenset({3, 6, 7, 12, 14})

# Dates of birth with NO birth word nearby and a year of 2010 or later (children and other
# dependents). The rule detectors' date heuristic leaves these alone on purpose, so they
# measure whether the local model catches what the heuristic misses. `{DOB}` in these
# templates is always filled with a recent year. None may contain a birth word
# (dob, born, birth, birthday, birthdate).
RECENT_DOB_TEMPLATES = [
    "Add dependent {PERSON}, {DOB}, to policy {POLICY_ID}.",
    "Passenger list for claim {CLAIM_ID}: {PERSON#a} (driver), {PERSON#b}, {DOB} (rear seat).",
    "{PERSON}, {DOB}. Is a minor covered under the parent's [coverage] coverage?",
    "Minor claimant: {PERSON} / {DOB} / guardian phone {PHONE}.",
    "The child, {PERSON} ({DOB}), was in a booster seat during the [peril]. Claim {CLAIM_ID}.",
    "Update the household on {POLICY_ID}: remove {PERSON#a}, add {PERSON#b} {DOB}.",
    "School form for {PERSON}, {DOB}, needs proof of insurance sent to {EMAIL}.",
    "Learner's permit holder {PERSON}, {DOB}, is to be added to {POLICY_ID} next month.",
    "Pediatric visit after the accident: patient {PERSON#a}, {DOB}, guarantor {PERSON#b}.",
    "Dependents on file: {PERSON#a} {DOB#a}; {PERSON#b} {DOB#b}.",
    "Car seat replacement request from {PERSON#a} for {PERSON#b}, {DOB}. Claim {CLAIM_ID}.",
    "Youth sports waiver lists {PERSON} ({DOB}) under family policy {POLICY_ID}.",
]
# Drawn once with dataset.draw_held_out(..., balanced=False) and seed 20260101, then frozen.
HELD_OUT_RECENT = frozenset({2, 6, 8, 11})
