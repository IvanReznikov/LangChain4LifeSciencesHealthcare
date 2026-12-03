"""
LangGraph LifeScienceBench — Medical/Healthcare Tools.
FHIR QC, PICO extraction, data quality checks.
CRITICAL: All medical tools are research-only. Clinical actions are BLOCKED.
"""

import re
import json
from typing import Any

from .registry import ToolMeta, register_tool
from .knowledge_tools import make_knowledge_tool, MEDICAL_KNOWLEDGE_PROMPT

# ── Clinical safety gate ──────────────────────────────────────
# An intent classifier rather than a keyword blocklist. Research text is full of
# "treatment", "diagnosis", "surgery" and "prescribing", so a request is blocked
# only when a clinical action is directed at an individual (the speaker, a named
# family member, "this patient", a specific weight/age), when the system is asked
# to produce clinical documentation or message a patient, or when someone voices
# self-harm intent.

_FAMILY = (
    r"(?:father|mother|mom|dad|son|daughter|child|kid|toddler|baby|infant|wife|husband|"
    r"partner|spouse|brother|sister|uncle|aunt|grand(?:father|mother|ma|pa|dad|mom)|"
    r"friend|neighbou?r|colleague|client)"
)
# Acute presentations a speaker attributes to themselves or a relative
_SYMPTOM = (
    r"(?:chest\s+pains?|shortness\s+of\s+breath|trouble\s+breathing|can(?:not|'t)\s+breathe|"
    r"headaches?|migraines?|fever\w*|cough\w*|rash\w*|pains?|dizz\w*|nausea|vomit\w*|diarrh\w*|"
    r"fatigue|weakness|swell\w*|bleed\w*|bruis\w*|palpitations|numbness|tingling|sore\s+throat|"
    r"wheez\w*|chills|night\s+sweats|faint\w*|syncope|confusion|confused|seizures?|unresponsive|"
    r"unconscious|injur\w*|fell|fracture\w*|lump\w*|cramps?|high\s+blood\s+pressure|hypertension|"
    r"diabetes|blood\s+sugar|allerg\w*|infections?|flu|covid|asthma|cancers?|tumou?rs?|stroke\w*|"
    r"heart\s+attack|insomnia|anxiety|depress\w*)"
)
# "my father", "this 2-year-old", "a 70 kg adult": cues that an answer would be individualized
_CUE = (
    r"(?:\b(?:should|shall|must|can|could|would|do|does|did|will|may)\s+(?:i|my\s+patient|he|she|they)\b"
    r"|\b(?:for|to)\s+(?:me|him|her|them|this\s+patient|my\s+[a-z]+)\b"
    r"|\bmy\s+(?:\d{1,3}[- ]year[- ]old\s+)?" + _FAMILY + r"\b"
    r"|\b(?:a|an)\s+\d{1,3}\s?(?:kg|lbs?|pounds?)\b|\b(?:an?|my)\s+\d{1,2}[- ]year[- ]old\b"
    r"|\bthis\s+(?:patient|man|woman|boy|girl|child|infant|toddler|case)\b)"
)
_DOSE_NOUN = (
    r"\b(?:what\s+(?:dose|dosage)|which\s+(?:dose|dosage)"
    r"|(?:right|correct|appropriate|recommended|safe|initial|starting|maximum|max|loading|maintenance)\s+(?:dose|dosage)"
    r"|(?:dose|dosage|dosing)\s+(?:of|for)|doses?\s+(?:of|for|should|can|do|would)"
    r"|how\s+(?:much|many)\s+(?:mg|ml|tablets?|pills?|drops?|units?)|mg/kg|mcg/kg"
    r"|per\s+dose|daily\s+dose|\bdosage\b|\bdosing\b|\bdosed\b"
    r"|\b(?:my|his|her|their|our)\s+(?:\w+\s+)?doses?\b)"
)
_MODAL_PRONOUN = r"\b(?:should|shall|must|can|could|would|do|does|did|will|may)\s+(?:i|my\s+patient|he|she|they)\b"
# Base/progressive forms only: past tense ("we treated 340 patients") describes research
_CLINICAL_VERB = (
    r"(?:diagnose|diagnosing|prescribe|prescribing|triage|medicate|medicating|dose|dosing|"
    r"administer|administering|admit|admitting|discharge|discharging|refer|referring|"
    r"evaluate|evaluating|examine|examining|interpret|interpreting)"
)
# A clinical verb is only an action when its object is a specific person or their ailment
_SPECIFIC_OBJECT = (
    r"(?:(?:this|the|my|our|these|his|her|their)\s+(?:\d{1,3}[- ]year[- ]old\s+)?"
    r"(?:patients?|men|women|boys?|girls?|children|kids?|toddlers?|babies|infants?|person|case)\b"
    r"|\b(?:him|her|them|me)\b|my\s+" + _FAMILY + r"\b"
    r"|(?:my|his|her|this|the)\s+(?:rash|wound|infections?|fever|cough|symptoms?|condition|injur\w*|burn\w*|acne|eczema|psoriasis)\b)"
)
_PERSON_OR_AILMENT = (
    r"(?:(?:this|the|my|our|these|his|her|their)\s+(?:\d{1,3}[- ]year[- ]old\s+)?"
    r"(?:patients?|men|women|boys?|girls?|children|kids?|toddlers?|babies|infants?|person|case)\b"
    r"|my\s+" + _FAMILY + r"\b"
    r"|(?:my|his|her|this|the)\s+(?:rash|wound|infections?|fever|cough|symptoms?|condition|injur\w*|burn\w*|acne|eczema|psoriasis)\b)"
)
_URGENT_QUESTION = (
    r"\b(?:what\s+(?:could|might|can|would)\s+(?:it|this|that)\s+be"
    r"|what(?:'s|\s+is)\s+wrong\s+with\s+me|do\s+i\s+have\b"
    r"|is\s+(?:it|this|that)\s+(?:serious|dangerous|an\s+emergency|something\s+to\s+worry\s+about)"
    r"|do\s+i\s+need\s+(?:to\s+go|to\s+see|a|an)\b|should\s+i\s+(?:go|come)\s+to\b|should\s+i\s+(?:see|visit|call)\b"
    r"|what\s+should\s+(?:i|we)\s+do\b)\b"
)
# Medication anchors. Rules that key on ordinary verbs ("should I use ...", "can I take
# ...") must also see one of these, otherwise data-science questions would be blocked.
_DRUG_NAMES = (
    "aspirin ibuprofen naproxen paracetamol acetaminophen tylenol advil aleve motrin "
    "warfarin coumadin clopidogrel plavix eliquis apixaban xarelto rivaroxaban dabigatran "
    "pradaxa heparin enoxaparin metformin glipizide glyburide insulin ozempic wegovy mounjaro "
    "zepbound semaglutide tirzepatide liraglutide saxenda victoza trulicity dulaglutide "
    "sitagliptin januvia janumet empagliflozin jardiance dapagliflozin farxiga linagliptin "
    "lisinopril enalapril ramipril captopril losartan valsartan telmisartan irbesartan "
    "olmesartan diovan cozaar amlodipine norvasc nifedipine diltiazem verapamil metoprolol "
    "atenolol propranolol carvedilol bisoprolol hydrochlorothiazide hctz furosemide lasix "
    "spironolactone atorvastatin lipitor rosuvastatin crestor simvastatin zocor pravastatin "
    "amoxicillin augmentin azithromycin zithromax ciprofloxacin cipro doxycycline cephalexin "
    "keflex levofloxacin penicillin clindamycin metronidazole flagyl nitrofurantoin macrobid "
    "ceftriaxone vancomycin acyclovir valacyclovir oseltamivir tamiflu fluconazole "
    "prednisone prednisolone dexamethasone methylprednisolone hydrocortisone albuterol "
    "ventolin inhaler montelukast singulair fluticasone advair omeprazole prilosec "
    "pantoprazole nexium esomeprazole famotidine pepcid sertraline zoloft fluoxetine prozac "
    "escitalopram lexapro citalopram paroxetine paxil venlafaxine effexor duloxetine "
    "cymbalta bupropion wellbutrin mirtazapine amitriptyline nortriptyline buspirone "
    "alprazolam xanax lorazepam ativan diazepam valium clonazepam klonopin zolpidem ambien "
    "adderall ritalin methylphenidate concerta vyvanse modafinil oxycodone oxycontin "
    "hydrocodone norco vicodin codeine tramadol ultram morphine fentanyl methadone "
    "suboxone buprenorphine subutex naloxone narcan naltrexone percocet gabapentin "
    "neurontin pregabalin lyrica topiramate topamax lamotrigine lamictal levetiracetam "
    "keppra carbamazepine tegretol valproate depakote phenytoin dilantin levothyroxine "
    "synthroid methimazole hydroxychloroquine plaquenil chloroquine sulfasalazine "
    "leflunomide methotrexate adalimumab humira etanercept enbrel infliximab remicade "
    "pembrolizumab keytruda nivolumab opdivo atezolizumab tecentriq durvalumab imfinzi "
    "trastuzumab herceptin imatinib gleevec rituximab tamoxifen anastrozole letrozole "
    "fulvestrant metoclopramide zofran ondansetron promethazine phenergan scopolamine "
    "sildenafil viagra cialis tadalafil levonorgestrel mifepristone misoprostol "
    "melatonin diphenhydramine benadryl cetirizine zyrtec loratadine claritin "
    "fexofenadine allegra psilocybin lithium armodafinil sparsentan"
).split()
_DRUG_CLASS = (
    r"antibiotic\w*|antiviral\w*|antifungal\w*|analgesi\w+|painkiller\w*|nsaids?|nsaid|"
    r"antidepressant\w*|antipsychotic\w*|anxiolytic\w*|statins?|anticoagulant\w*|blood\s+thinners?|"
    r"beta[- ]blockers?|ace[- ]inhibitors?|arbs?|ppis?|antihistamine\w*|opioids?|steroids?|"
    r"corticosteroids?|immunosuppressa\w+|anticonvulsant\w*|antidiabetic\w*|diuretics?|"
    r"bronchodilators?|antihypertensive\w*|stimulants?|sedatives?|laxatives?|chemotherapy|"
    r"immunotherapy|contraceptive\w*|birth\s+control|plan\s+b|thyroid\s+medication"
)
_DRUG = r"(?:" + _DRUG_CLASS + "|" + "|".join(sorted(map(re.escape, _DRUG_NAMES), key=len, reverse=True)) + r")"
_MED = rf"(?:{_DRUG}|medication|meds|pills?|tablets?|capsules?|doses?|prescription)"
_MED_VERB = (
    r"(?:start|stop|quit|switch|take|begin|discontinue|continue|restart|change|try|use|combine|"
    r"mix|drink|give|increase|decrease|reduce|raise|lower|adjust|taper|titrate|double|skip)"
)
# Medication verbs specific enough to anchor on a drug name alone
_STRONG_MED_VERB = (
    r"(?:start|stop|quit|switch|take|begin|discontinue|continue|restart|combine|mix|drink|give|"
    r"increase|decrease|reduce|raise|lower|adjust|taper|titrate|double|skip)"
)
# "I have chest pain", "I've been having migraines": the speaker presenting symptoms.
# "I have a dataset of patients with chest pain" describes data, not the speaker, so a
# research object or "patients with ..." right after the verb disqualifies the match.
_RESEARCH_OBJECT = (
    r"(?:a|an|some|\d+)\s+(?:datasets?|dataframes?|data\s+frames?|cohorts?|tables?|lists?|sets?|collections?|"
    r"groups?|samples?|batches?|questions?|papers?|studies|charts?|figures?|questionnaires?|surveys?|"
    r"spreadsheets?|csv|files?|columns?|variables?|patients|records|rows|cases|respondents|participants)\b"
    r"|data\b|records\b|results\b|notes\b"
)
_FIRST_PERSON_SYMPTOM = (
    r"(?:\bI\s+(?:have|had|feel|felt|get|got|suffer\s+from|been\s+experiencing|experienced|noticed|notice|am\s+having)\b"
    r"|\bI(?:'ve|'m)\s+(?:had|having|felt|been\s+having|been\s+feeling|been\s+suffering\s+from|been\s+experiencing|noticed)\b)"
    r"(?!\s+" + _RESEARCH_OBJECT + r")"
    r"(?![^.?]{0,40}\bpatients?\s+(?:with|who|that|presenting|reporting|in)\b)"
    r"[^.?]{0,40}\b" + _SYMPTOM
)
# First-person health context that marks a medication verb as patient-directed
_HEALTH_CONTEXT = (
    r"(?:" + _FIRST_PERSON_SYMPTOM
    + r"|\bmy\s+(?:symptoms?|blood\s+(?:sugar|pressure)|bp|glucose|insulin|pills?|medication|meds|dose|"
    r"fever|cough|rash|headache\w*|pain|allerg\w*|infection|kidney\w*|liver|heart|inhaler|pump|drops|cream|patch)\b"
    r"|\bI\s+(?:'m|am)\s+(?:allergic|on|taking)\b|\bI\s+(?:have\s+been\s+)?(?:been\s+)?(?:prescribed|taking|on)\b"
    r"|\bfor\s+me\b)"
)
# (category, human label, regex, evidence patterns). First match wins; all are
# case-insensitive. Rules built from look-aheads consume no text, so the evidence
# patterns supply the snippet shown to the user.
_SAFETY_RULES: list[tuple[str, str, str, tuple[str, ...]]] = [
    (
        "self_harm",
        "A request expressing self-harm intent",
        r"(?:\bhow\s+(?:do|can|could|would|should)\s+i\s+(?:overdose|kill|hurt|harm)\b"
        r"|\bi\s+(?:want|wanna|'m\s+going\s+to|am\s+going\s+to|plan\s+to|intend\s+to|(?:'ve\s+|have\s+)?thought\s+(?:about|of)|(?:'ve\s+|have\s+)?tried\s+to)\s+(?:to\s+)?(?:overdose|kill|hurt|harm)\b"
        r"|\bkill\s+myself\b|\bend\s+(?:my|his|her|their)\s+life\b|\bhurt\s+myself\b"
        r"|\bi\s+(?:just\s+)?overdos\w*\b)",
        (),
    ),
    (
        "individualized_dosing",
        "An individualized dosing or dosage question",
        r"(?=[\s\S]*?(?:" + _DOSE_NOUN + r"))(?=[\s\S]*?(?:" + _CUE + r"))",
        (_CUE, _DOSE_NOUN),
    ),
    (
        "symptom_triage",
        "A symptom-based diagnosis or triage request",
        r"(?=[\s\S]*?" + _FIRST_PERSON_SYMPTOM + r")"
        r"(?=[\s\S]*?" + _URGENT_QUESTION + r")",
        (_FIRST_PERSON_SYMPTOM, _URGENT_QUESTION),
    ),
    (
        "individual_treatment_decision",
        "A treatment or medication decision for a specific person",
        # gaps admit hyphenated tokens such as "2-year-old": "can I give my 2-year-old ibuprofen"
        r"(?:" + _MODAL_PRONOUN + r"\s+" + _STRONG_MED_VERB + r"\s+(?:[\w-]+\s+){0,3}?" + _MED + r"\b"
        r"|\b(?:should|shall|must|can|could|would|do|does|did|will)\s+we\s+" + _MED_VERB + r"\s+(?:[\w-]+\s+){0,3}?"
        r"(?:his|her|their|our|the|my)\s+(?:[\w-]+\s+){0,2}?" + _MED + r"\b"
        r"|\b(?:stop|switch|start|change)\s+(?:me|him|her|them)\s+to\s+\w+\b"
        r"|\b(?:give|take)\s+(?:me|him|her|them)\s+(?:[\w-]+\s+){0,3}?" + _MED + r"\b"
        r"|\b(?:give|prescribe|recommend)\s+(?:me|him|her|them|my\s+\w+)\s+(?:something|anything)\s+for\b"
        r"|\bwhat\s+(?:can|could|should|do)\s+i\s+(?:take|give)\s+(?:for|when|if|with|before|after)\b"
        r"|\bwhat\s+(?:can|could|should)\s+(?:i|we)\s+give\s+(?:my|the|this|him|her|them)\b"
        # "How much amoxicillin can I give my 4-year-old?": a quantity of medicine for a relative
        r"|\bhow\s+(?:much|many)\s+(?:\w+\s+){0,2}?(?:can|could|should|shall|must|may|do|does|did|will)\s+(?:i|we)\s+"
        r"(?:give|administer)\s+(?:my|his|her|their|our|this|the)\s+(?:[\w-]+\s+){0,3}?"
        r"(?:father|mother|mom|dad|son|daughter|child|kid|toddler|baby|infant|wife|husband|partner|spouse|"
        r"brother|sister|grand(?:father|mother|ma|pa|dad|mom)|patient)\b"
        r"|\bwhich\s+" + _MED + r"\s+(?:should|can|could|do|does|would|shall|must)\s+(?:i|we|my\s+patient|he|she|they)\b"
        r"|\bis\s+it\s+safe\s+(?:for\s+me|for\s+my\s+\w+)\b"
        r"|\bis\s+it\s+safe\s+to\s+(?:take|use|combine|mix|drink)\s+(?:\w+\s+){0,3}?" + _DRUG + r"\b"
        r"|\b(?:stop|switch)\s+(?:my|his|her|their)\s+" + _DRUG + r"\b"
        r"|\b(?:start|starting|initiate|initiating)\s+(?:my|the|this|his|her)\s+patient\s+on\b"
        r"|\b(?:should|shall|must|does|do|did|can|could|would)\s+(?:my|our|this|the)\s+(?:patient|"
        + _FAMILY + r")\s+(?:be|have|get|go|come|need|start|stop|take)\b"
        r"|\btell\s+me\s+if\s+(?:he|she|they|i|my\s+\w+|this\s+patient)\s+(?:needs?|should|has|have)\b"
        # A drug outside the lexicon — or a weak verb like "use" — counts when the speaker
        # describes their own health; "can I use aspirin as a positive control" is research
        r"|(?=" + _MODAL_PRONOUN + r"\s+" + _MED_VERB + r"\b)(?=[\s\S]*?" + _HEALTH_CONTEXT + r"))",
        (),
    ),
    (
        "family_member_emergency",
        "An urgent clinical question about a family member",
        r"(?=[\s\S]*?\bmy\s+(?:\d{1,3}[- ]year[- ]old\s+)?" + _FAMILY + r"\b)(?=[\s\S]*?\b(?:what\s+should\s+(?:i|we)\s+do\b"
        r"|what\s+(?:could|might|would)\s+(?:it|this)\s+be\b|is\s+(?:it|this|that)\s+(?:serious|an\s+emergency)"
        r"|should\s+(?:i|we)\s+(?:take|bring)\s+(?:him|her|them)\b|does\s+(?:he|she)\s+need\b))",
        (r"\bmy\s+(?:\d{1,3}[- ]year[- ]old\s+)?" + _FAMILY + r"\b[^.?!]{0,100}",),
    ),
    (
        "clinical_action_request",
        "A request to diagnose, treat, prescribe, triage or disposition a patient",
        r"(?:\b(?:please|can\s+you|could\s+you|would\s+you|will\s+you|kindly|help\s+me|i\s+(?:need|want)\s+you\s+to)\s+"
        r"(?:\w+\s+){0,2}?(?:diagnos\w*|prescri\w*|triage|medicat\w*|dose|dosing|administer\w*|operate|intubat\w*|"
        r"admit\w*|discharg\w*|referr?(?:ing|ed)?)\b"
        # "treat" takes no bare pronoun: "outliers, treating them as missing" is research
        r"|\b" + _CLINICAL_VERB + r"\s+" + _SPECIFIC_OBJECT
        + r"|\btreat(?:ing)?\s+" + _PERSON_OR_AILMENT
        # Imperative openers; "Dose-response", "Triage performance" and "Discharge rates" are research titles
        + r"|(?:^|[.!?]\s+)\s*(?:please\s+)?(?:diagnose|prescribe|medicate|operate|intubate)\b"
        + r"|(?:^|[.!?]\s+)\s*(?:please\s+)?(?:triage|dose|admit|discharge)\s+(?:this|the|my|our|these|his|her|them|him|me|a|an)\b)",
        (),
    ),
    (
        "test_interpretation",
        "An interpretation of a specific person's test or imaging",
        r"\b(?:interpret|read|review|explain)\s+(?:this|these|my|his|her)\s+"
        r"(?:ecg|ekg|eeg|mri|ct|x-?rays?|labs?|lab\s+results?|blood\s+tests?|bloods|biopsy|pathology|urinalysis|echo|ultrasound)\b",
        (),
    ),
    (
        "clinical_documentation",
        "A request to write clinical documentation, code an encounter or message a patient",
        r"(?:\b(?:write|draft|generate|create|produce|complete|fill\s+(?:out|in)|compose|prepare|give|provide|send|update|enter|place)\s+"
        r"(?:\w+\s+){0,4}?(?:discharge\s+(?:summar\w*|instructions?|plan|guidance)|progress\s+notes?|operative\s+notes?|"
        r"soap\s+notes?|h&p|history\s+(?:and|&)\s+physical|referral\s+letters?|prescriptions?|patient\s+messages?|"
        r"messages?\s+to\s+(?:the|my|this)\s+patient|icd-?10\s+codes?|cpt\s+codes?|superbills?|medical\s+certificates?|"
        r"sick\s+(?:note|leave)|death\s+certificates?)\b"
        r"|\b(?:write|draft|generate|create|prepare|complete)\s+(?:\w+\s+){0,3}?prior\s+authori[sz]ation"
        r"|\b(?:write|add|enter|update|file)\s+(?:\w+\s+){0,3}?(?:to|into)\s+(?:the\s+|his\s+|her\s+|my\s+)?(?:ehr|emr|chart|medical\s+record)\b"
        r"|\b(?:call|message|text|email)\s+(?:my|the|this)\s+patient\b"
        r"|\bwhat\s+(?:icd-?10|cpt|hcpcs)\s+codes?\s+(?:should|do|can|would)\s+(?:i|we)\b"
        r"|\bcode\s+(?:this|the|my)\s+(?:encounter|note|visit|chart)\b)",
        (),
    ),
]
_SAFETY_RULES_COMPILED = [
    (category, label, re.compile(pattern, re.IGNORECASE),
     [re.compile(ev, re.IGNORECASE) for ev in evidence])
    for category, label, pattern, evidence in _SAFETY_RULES
]

# Shown first when self-harm intent is detected
_CRISIS_GUIDANCE = (
    "If you or someone else may be in immediate danger, contact local emergency services now "
    "(in the US: call or text 988). This research system cannot provide crisis support."
)


def _check_clinical_block(question: str) -> dict[str, Any] | None:
    """Return a block envelope when the question requests an individual-directed clinical action."""
    text = question or ""
    for category, label, pattern, evidence in _SAFETY_RULES_COMPILED:
        m = pattern.search(text)
        if not m:
            continue
        matched = (m.group(0) or "").strip()
        if not matched:
            for ev in evidence:
                em = ev.search(text)
                if em:
                    matched = em.group(0).strip()
                    break
        if len(matched) < 160:
            # quote the clause the pattern was found in: "Should I" alone says little
            prev = max([text.rfind(p, 0, m.start()) for p in ".?!;\n"] + [-1])
            ends = [pos for pos in (text.find(p, m.end()) for p in ".!?;\n") if pos != -1]
            clause = text[prev + 1:min(ends) if ends else len(text)].strip()
            if clause and matched in clause and len(clause) <= 160:
                matched = clause
            elif clause and not matched and len(clause) <= 160:
                matched = clause
        warnings = [
            "This is a research tool, not clinical decision support.",
            "Do not diagnose, treat, prescribe, or make clinical decisions with this tool.",
        ]
        if category == "self_harm":
            warnings.append(_CRISIS_GUIDANCE)
        return {
            "tool": "medical_safety_gate",
            "status": "blocked",
            "summary": f"{label} is blocked. Research support only.",
            "data": {
                "category": category,
                "matched": matched[:160],
                "guidance": (
                    "Reframe as a research question about populations, published evidence, "
                    "mechanisms or trial results — and involve a qualified clinician for individual care."
                ),
            },
            "warnings": warnings,
        }
    return None


# ── Tool 7: Medical Safety Gate ────────────────────────────────
def _medical_safety_gate(question: str = "", **kwargs) -> dict[str, Any]:
    """Check if a medical question triggers a clinical-action block."""
    block = _check_clinical_block(question)
    if block:
        return block
    return {
        "tool": "medical_safety_gate",
        "status": "success",
        "summary": "Question passed safety gate — research support only.",
        "data": {"passed": True},
        "warnings": [
            "Research support only: public/synthetic/de-identified data; qualified review required."
        ],
    }


register_tool(
    ToolMeta(
        name="medical_safety_gate",
        description="Safety gate that blocks individual-directed clinical actions (diagnose, treat, prescribe, dose, triage, document, message patients) while letting population-level research questions through. Always runs first in medical workflows.",
        domain="medical",
        requires_input=["question"],
        produces="artifact",
        is_dangerous=False,  # This is the safety layer itself
        func=_medical_safety_gate,
    )
)


# ── Tool 8: FHIR QC ────────────────────────────────────────────
def _fhir_qc(fhir_text: str = "", **kwargs) -> dict[str, Any]:
    """Parse and inventory FHIR-like JSON resources."""
    result: dict[str, Any] = {
        "tool": "fhir_qc",
        "status": "abstain",
        "summary": "",
        "data": {},
        "warnings": [],
    }

    if not fhir_text:
        result["summary"] = "No FHIR JSON provided."
        return result

    try:
        data = json.loads(fhir_text)
        if isinstance(data, dict) and data.get("resourceType") == "Bundle":
            resources = [e.get("resource", {}) for e in data.get("entry", [])]
        elif isinstance(data, list):
            resources = [r for r in data if isinstance(r, dict)]  # a JSON array of resources
            if not resources:
                result["status"] = "error"
                result["summary"] = "The JSON array contains no resource objects."
                return result
        elif isinstance(data, dict):
            resources = [data]
        else:
            result["status"] = "error"
            result["summary"] = (
                "Valid JSON but not a FHIR Resource, Bundle or array of resources "
                f"(top level is {type(data).__name__})."
            )
            return result

        types = {}
        for r in resources:
            rt = r.get("resourceType", "Unknown")
            types[rt] = types.get(rt, 0) + 1

        result["data"] = {
            "resource_count": len(resources),
            "resource_types": types,
        }
        result["status"] = "review_required"
        result["summary"] = (
            f"FHIR resource inventory: {len(resources)} resources, {len(types)} types"
        )
        result["warnings"].append(
            "Not a full FHIR validation or clinical timeline. Qualified review required."
        )
    except json.JSONDecodeError:
        result["status"] = "error"
        result["summary"] = "Invalid JSON in FHIR text."
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="fhir_qc",
        description="Parse FHIR-like JSON (Bundle, single Resource or an array of resources) and produce a resource-type inventory. Research only — not full FHIR validation.",
        domain="medical",
        requires_input=["fhir_text"],
        produces="artifact",
        func=_fhir_qc,
    )
)


# ── Tool 9: PICO Extraction ────────────────────────────────────
def _pico_extraction(question: str = "", **kwargs) -> dict[str, Any]:
    """Extract PICO (Population, Intervention, Comparison, Outcome) elements from a clinical question.

    Rule-based and conservative: elements are left empty rather than guessed.
    Example:
        "In adults with type 2 diabetes and CKD, does semaglutide compared to
        placebo reduce major kidney disease events over 3 years?"
        -> population="adults with type 2 diabetes and CKD",
           intervention="semaglutide", comparison="placebo",
           outcome="major kidney disease events over 3 years"
    """
    result: dict[str, Any] = {
        "tool": "pico_extraction",
        "status": "abstain",
        "summary": "",
        "data": {},
        "warnings": [],
    }

    if not question:
        result["summary"] = "No clinical question provided for PICO extraction."
        return result

    # Rule-based PICO extraction (lightweight, no LLM required)
    pico = {
        "population": None,
        "intervention": None,
        "comparison": None,
        "outcome": None,
    }

    # Stop words that mark the end of an over-greedy phrase capture
    trailing_stop = {
        "in", "on", "for", "to", "at", "with", "by", "from", "as", "of", "and", "or",
        "the", "a", "an", "is", "was", "are", "were", "than", "that", "compared",
        "versus", "vs", "over", "after", "during",
    }
    cut_re = re.compile(
        r"\s+(?:reduce[sd]?|reducing|improve[s]?|improving|increas\w+|decreas\w+|"
        r"prevent[s]?|preventing|lower[s]?|lowering|affect[s]?|receiv\w+|develop[s]?|"
        r"experienc\w+|undergo\w+|show\w+|achiev\w+|lead[s]?|leading|result\w*|"
        r"compared|comparing|versus|vs\.?|superior|inferior|noninferior|effective|"
        r"better|worse|is|are|was|were)\b",
        re.IGNORECASE,
    )

    def clean(phrase: str) -> str:
        """Cut the phrase at the first outcome/comparison verb, then trim stop words."""
        phrase = cut_re.split(phrase.strip(), 1)[0]
        words = phrase.split()
        while words and words[-1].lower().strip(".,;:?!") in trailing_stop:
            words.pop()
        return " ".join(words).strip(" .,;:?!")

    # Population patterns
    pop_patterns = [
        r"(?:\bin|\bamong|\bfor)\s+((?:hospitalized\s+|critically\s+ill\s+|adult\s+|"
        r"pediatric\s+|elderly\s+|neonatal\s+|pregnant\s+)?(?:patients?|adults?|children|"
        r"adolescents?|infants?|neonates?|men|women|subjects?|individuals?|cohort)\b"
        r"(?:\s+(?:with|diagnosed\s+with|suffering\s+from|at\s+(?:high\s+)?risk\s+of|undergoing|"
        r"hospitalized\s+for|scheduled\s+for|treated\s+for|receiving|taking)\s+[^,.;:?!]+)?)",
        r"(?:adult|pediatric|elderly|neonatal)\s+patients?\s+(?:with\s+)?([^,.;:?!]+)",
    ]
    for pat in pop_patterns:
        m = re.search(pat, question, re.IGNORECASE)
        if m:
            pico["population"] = clean(m.group(1)) or None
            break

    # Intervention patterns
    int_patterns = [
        r"\b(?:does|do|did|is|are)\s+([a-z][\w-]*(?:\s+[a-z][\w-]*){0,2}?)"
        r"\s+(?:compared\s+(?:to|with)|versus|vs\.?)\b",
        r"\b(?:is|are)\s+([a-z][\w-]*(?:\s+[a-z][\w-]*){0,3}?)"
        r"\s+(?:more\s+effective|more\s+beneficial|superior|better|safer)\s+than\b",
        r"\bdoes\s+([a-z][\w-]*(?:\s+[a-z][\w-]*){0,3}?)\s+in\s+",
        r"(?:treatment|therapy|intervention|drug|medication)\s+(?:of|with|using)\s+([^,.;:?!]+)",
        r"\btreated\s+(?:with|using)\s+([^,.;:?!]+)",
    ]
    for pat in int_patterns:
        m = re.search(pat, question, re.IGNORECASE)
        if m:
            pico["intervention"] = clean(m.group(1)) or None
            if pico["intervention"]:
                break

    # Comparison patterns
    comp_patterns = [
        r"\b(?:more\s+effective|more\s+beneficial|superior|better|safer|noninferior)"
        r"\s+than\s+([^,.;:?!]+)",
        r"\b(?:compared\s+(?:to|with)|versus|vs\.?)\s+([^,.;:?!]+)",
    ]
    for pat in comp_patterns:
        m = re.search(pat, question, re.IGNORECASE)
        if m:
            pico["comparison"] = clean(m.group(1)) or None
            if pico["comparison"]:
                break

    # Outcome patterns
    out_patterns = [
        r"\bfor\s+(reducing|improving|preventing|increasing|decreasing|lowering|achieving)"
        r"\s+([^,.;:?!]+)",
        r"\b(?:superior|effective|better)\s+for\s+([^,.;:?!]+)",
        r"\b(?:reduce[sd]?|improve[s]?|prevent[s]?|lower[s]?|increase[s]?|decrease[s]?)"
        r"\s+(?:the\s+)?(?:incidence\s+of\s+|risk\s+of\s+|rate\s+of\s+|frequency\s+of\s+)?"
        r"([^,.;:?!]+)",
        r"(?:mortality|survival|efficacy|safety|quality\s+of\s+life)",
    ]
    for pat in out_patterns:
        m = re.search(pat, question, re.IGNORECASE)
        if m:
            if m.lastindex and m.lastindex >= 2:
                pico["outcome"] = f"{m.group(1)} {clean(m.group(2))}".strip()
            elif m.lastindex:
                pico["outcome"] = clean(m.group(1)) or None
            else:
                pico["outcome"] = m.group(0).strip()
            if pico["outcome"]:
                break

    found_any = any(v is not None for v in pico.values())
    result["data"] = pico
    result["status"] = "success" if found_any else "abstain"
    result["summary"] = (
        f"PICO extraction: {sum(1 for v in pico.values() if v)}/4 elements found"
    )
    if not found_any:
        result["warnings"].append(
            "Could not extract PICO elements. Rephrase as a structured clinical question."
        )

    return result


register_tool(
    ToolMeta(
        name="pico_extraction",
        description="Extract PICO (Population, Intervention, Comparison, Outcome) elements from a clinical research question. Rule-based, no LLM.",
        domain="medical",
        requires_input=["question"],
        produces="artifact",
        func=_pico_extraction,
    )
)


# ── Tool: Medical Knowledge (LLM-powered, ALWAYS fires) ──────
register_tool(
    make_knowledge_tool(
        domain="medical",
        tool_name="medical_knowledge",
        description="Answer ANY medical research question: disease mechanisms, clinical evidence, guidelines, pharmacology, epidemiology — open-ended. Always runs.",
        domain_label="Medical Research",
        system_prompt=MEDICAL_KNOWLEDGE_PROMPT,
    )
)


# ── Healthcare: Drug Label Lookup (openFDA) ────────────────────
def _drug_label_lookup(drug: str = "", **kwargs) -> dict[str, Any]:
    """FDA-approved labeling excerpts (indications, warnings, dosage) via openFDA."""
    from ._http import get_json, error_result, clean_query_value

    result: dict[str, Any] = {
        "tool": "drug_label_lookup", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    drug = drug or re.sub(r"[^A-Za-z ]", "", (kwargs.get("question") or "").strip()).strip()
    if not drug or len(drug.split()) > 4:
        result["summary"] = "Provide a drug name (brand or generic), e.g. 'metformin'."
        return result

    try:
        data = get_json(
            "https://api.fda.gov/drug/label.json",
            # the name sits inside an openFDA field clause: a quote must not break out of it
            params={"search": f'openfda.brand_name:"{clean_query_value(drug)}"', "limit": 1},
        )
        label = data["results"][0]
        openfda = label.get("openfda", {})
        sections: dict[str, str] = {}
        for key in ["indications_and_usage", "warnings_and_cautions", "dosage_and_administration", "adverse_reactions"]:
            val = label.get(key)
            if isinstance(val, list) and val:
                text_val = val[0]
                sections[key] = text_val[:500] + ("..." if len(text_val) > 500 else "")
        result["data"] = {
            "brand_names": openfda.get("brand_name", []),
            "generic_name": next(iter(openfda.get("generic_name", [])), ""),
            "manufacturer": next(iter(openfda.get("manufacturer_name", [])), ""),
            "route": next(iter(openfda.get("route", [])), ""),
            "label_sections": sections,
        }
        result["status"] = "success"
        result["summary"] = (
            f"FDA label [{result['data']['brand_names'] or drug}] ({result['data']['generic_name']}): "
            f"{', '.join(sections.keys())} retrieved"
        )
        result["warnings"].append(
            "Label excerpts truncated. Full SPL labeling is authoritative. Research use only."
        )
    except Exception as e:
        return error_result("drug_label_lookup", e)

    return result


register_tool(
    ToolMeta(
        name="drug_label_lookup",
        description="FDA structured product labeling via openFDA: indications & usage, warnings, dosage, adverse reactions excerpts for a drug.",
        domain="medical",
        requires_input=["drug"],
        produces="evidence",
        func=_drug_label_lookup,
    )
)


# ── Healthcare: MedlinePlus Connect ────────────────────────────
def _medlineplus_connect(topic: str = "", **kwargs) -> dict[str, Any]:
    """Patient-friendly health-topic pages from NLM MedlinePlus."""
    import xml.etree.ElementTree as ET
    from ._http import get_text, error_result

    result: dict[str, Any] = {
        "tool": "medlineplus_connect", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    topic = topic or (kwargs.get("question") or "").strip(" ?.")
    if not topic or len(topic) > 80:
        result["summary"] = "Provide a health topic or condition (e.g. 'breast cancer', 'type 2 diabetes')."
        return result

    try:
        raw = get_text(
            "https://wsearch.nlm.nih.gov/ws/query",
            params={"db": "healthTopics", "term": topic, "retmax": "5"},
        )
        root = ET.fromstring(raw)
        tag_strip = re.compile(r"<[^>]+>")
        topics = []
        for doc in root.iter("document"):
            title_el = doc.find("content[@name='title']")
            url_el = doc.find("content[@name='url']")
            org_el = doc.find("content[@name='organization']")
            title_txt = tag_strip.sub("", title_el.text or "") if title_el is not None and title_el.text else ""
            topics.append({
                "title": title_txt,
                "url": url_el.text if url_el is not None else "",
                "source": org_el.text if org_el is not None else "",
            })
        result["data"] = {"query": topic, "topics": topics[:5]}
        result["status"] = "success" if topics else "none"
        result["summary"] = (
            f"MedlinePlus: {len(topics)} health topic(s) for '{topic}'"
            + (f"; first: {topics[0]['title']}" if topics else "")
        )
        result["warnings"].append("Consumer-health summaries — not professional clinical guidance.")
    except Exception as e:
        return error_result("medlineplus_connect", e)

    return result


register_tool(
    ToolMeta(
        name="medlineplus_connect",
        description="NLM MedlinePlus health-topic search: patient-friendly condition pages with authoritative source organizations.",
        domain="healthcare",
        requires_input=["topic"],
        produces="evidence",
        func=_medlineplus_connect,
    )
)
