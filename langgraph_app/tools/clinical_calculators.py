"""
LangGraph LifeScienceBench - Clinical point-of-care calculators (research context).

Formula credits:
- Cockcroft-Gault CrCl: Cockcroft & Gault (1976) Nephron
- CKD-EPI 2021 race-free eGFR: Inker et al. (2022) NEJM / NKF-ASN task force
- MELD-Na (2016): Kim et al. (2008) / Biggins (2006); UNOS-OPTN policy constants
- Child-Pugh: Pugh et al. (1973) Br J Surg
- QT corrections: Bazett (1920), Fridericia (1920), Framingham (Sagie 1992), Hodges (1983);
  sex-specific cutoffs per AHA/ACC scientific statement (Rautaharju 2010)
- CHA2DS2-VASc: Lip et al. (2010) Chest;  HAS-BLED: Pisters et al. (2010) Chest
- Opioid MME conversion factors: CDC Clinical Practice Guideline for Prescribing Opioids
  for Pain - United States, 2022 (MMWR Recomm Rep 2022;71[RR-3]), Table

RESEARCH/EDUCATION USE ONLY - not a medical device; never guide care without
certified systems and qualified clinicians.
"""

import re
from typing import Any

from .registry import ToolMeta, register_tool


def _result(tool: str) -> dict[str, Any]:
    return {"tool": tool, "status": "abstain", "summary": "", "data": {}, "warnings": []}


_BANNER = [
    "Research/education calculator - not for patient care.",
    "Interpret alongside full clinical context.",
]


def _num(value, name: str, lo=None, hi=None) -> float:
    """Coerce numeric input with sanity bounds."""
    x = float(value)
    if lo is not None and x < lo:
        raise ValueError(f"{name}={x} below plausible minimum {lo}")
    if hi is not None and x > hi:
        raise ValueError(f"{name}={x} above plausible maximum {hi}")
    return x


# ── Renal function ─────────────────────────────────────────────
def _renal_function(age_years: int = 0, sex: str = "", serum_creatinine_mg_dl: float = 0,
                    weight_kg: float = 0, height_cm: float = 0, **kwargs) -> dict[str, Any]:
    """Cockcroft-Gault CrCl + CKD-EPI 2021 race-free eGFR."""
    result = _result("renal_function")
    try:
        age = _num(age_years, "age", 18, 110)
        scr = _num(serum_creatinine_mg_dl, "serum_creatinine", 0.1, 25)
        sex_l = (sex or "").strip().lower()
        if sex_l not in ("male", "female", "m", "f"):
            result["summary"] = "sex must be male/female."
            return result
        female = sex_l.startswith("f")

        # Cockcroft-Gault (requires weight)
        cg = None
        if weight_kg:
            wt = _num(weight_kg, "weight_kg", 20, 350)
            factor = 0.85 if female else 1.0
            cg = round((140 - age) * wt * factor / (72 * scr), 1)

        # CKD-EPI 2021 (race-free)
        kappa = 0.7 if female else 0.9
        alpha = -0.241 if female else -0.30
        ratio = scr / kappa
        egfr = (
            142
            * (min(ratio, 1.0) ** alpha)
            * (max(ratio, 1.0) ** -1.200)
            * (0.9938 ** age)
            * (1.012 if female else 1.0)
        )
        egfr = round(egfr, 1)

        stage_map = [(90, "G1 normal/high"), (60, "G2 mildly decreased"),
                     (45, "G3a mild-moderate"), (30, "G3b moderate-severe"),
                     (15, "G4 severely decreased"), (0, "G5 kidney failure")]
        gfr_stage = next(label for cut, label in stage_map if egfr >= cut)

        result["data"] = {
            "inputs": {"age": age, "sex": "female" if female else "male",
                       "scr_mg_dl": scr, "weight_kg": weight_kg or None},
            "cockcroft_gault_crcl_ml_min": cg,
            "ckd_epi_2021_egfr_ml_min_173": egfr,
            "kdigo_gfr_category": gfr_stage,
        }
        result["status"] = "success"
        parts = [f"eGFR {egfr} ({gfr_stage})"]
        if cg is not None:
            parts.append(f"CrCl {cg}")
        result["summary"] = " | ".join(parts)
        result["warnings"].extend(_BANNER + [
            "CG overestimates in obesity/edema (use adjusted or ideal body weight per protocol).",
        ])
    except ValueError as ve:
        result["summary"] = f"Input out of range: {ve}"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="renal_function",
        description="Renal function: Cockcroft-Gault CrCl and CKD-EPI 2021 race-free eGFR with KDIGO category (age, sex, SCr, optional weight).",
        domain="healthcare",
        requires_input=["age_years", "sex", "serum_creatinine_mg_dl"],
        produces="artifact",
        func=_renal_function,
    )
)


# Child-Pugh point scales keyed by normalised grade terms ('grade 2' / 'Stage II' -> '2' / 'ii')
_CP_ASCITES = {
    "none": 1, "no": 1, "absent": 1, "0": 1,
    "mild": 2, "trace": 2, "small": 2, "slight": 2, "minimal": 2, "1": 2, "i": 2,
    "moderate": 3, "moderatesevere": 3, "moderatetosevere": 3, "severe": 3,
    "large": 3, "tense": 3, "massive": 3, "refractory": 3, "2": 3, "ii": 3, "3": 3, "iii": 3, "4": 3, "iv": 3,
}
# Hepatic encephalopathy: grade 1-2 = 2 pts, grade 3-4 = 3 pts
_CP_ENCEPHALOPATHY = {
    "none": 1, "no": 1, "absent": 1, "0": 1,
    "mild": 2, "1": 2, "i": 2, "2": 2, "ii": 2,
    "moderate": 3, "severe": 3, "3": 3, "iii": 3, "4": 3, "iv": 3,
}
_CP_HINTS = {
    "ascites": "none | mild/trace/small | moderate-to-severe (large, tense, refractory)",
    "encephalopathy": "none | grade 1-2 | grade 3-4",
}


# ── Liver disease scores ───────────────────────────────────────
def _liver_scores(bilirubin_mg_dl: float = 0, inr: float = 0, creatinine_mg_dl: float = 0,
                  sodium_mmol_l: float = 0, dialysis_sessions: int = 0,
                  ascites: str = "", encephalopathy: str = "", albumin_g_dl: float = 0,
                  pt_seconds: float = 0, **kwargs) -> dict[str, Any]:
    """MELD-Na (2016) and Child-Pugh classification."""
    result = _result("liver_scores")
    try:
        bili = _num(bilirubin_mg_dl, "bilirubin", 0, 60)
        inrv = _num(inr, "INR", 0.5, 15)
        creat = _num(creatinine_mg_dl, "creatinine", 0.1, 20)
        creat = min(creat, 4.0)
        if dialysis_sessions >= 2:
            creat = 4.0
        na = _num(sodium_mmol_l, "sodium", 100, 180)
        na = min(max(na, 125.0), 137.0)

        import math as _math

        meld_initial = (
            0.957 * _math.log(max(creat, 1.0))
            + 0.378 * _math.log(max(bili, 1.0))
            + 1.120 * _math.log(max(inrv, 1.0))
            + 0.643
        ) * 10
        meld = round(min(max(meld_initial, 6.0), 40.0))
        meld_na = round(min(max(meld + 1.32 * (137 - na) - 0.033 * meld * (137 - na), 6.0), 40.0))

        # Child-Pugh points. The published bands are inclusive at both ends
        # (bilirubin <2 = 1, 2-3 = 2, >3 = 3; INR 1.7-2.3 and PT 4-6 s are 2-point bands),
        # so only the last cut-off is inclusive.
        def pts(value, cuts, pts_list):
            for i, thr in enumerate(cuts):
                if value < thr or (value == thr and i == len(cuts) - 1):
                    return pts_list[i]
            return pts_list[-1]

        bili_p = pts(bili, [2, 3], [1, 2, 3])
        inr_p = pts(inrv, [1.7, 2.3], [1, 2, 3])
        alb = _num(albumin_g_dl, "albumin", 0.5, 6) if albumin_g_dl else None
        if alb is not None:
            alb_p = 1 if alb > 3.5 else 2 if alb >= 2.8 else 3
        else:
            alb_p = None

        grade_warnings: list[str] = []

        def grade_term(term: str, scale: dict[str, int], label: str) -> int | None:
            # "grade 3", "Stage II", "moderate-severe", bare digits -> Child-Pugh points
            t = re.sub(r"[\s\-_.]+", "", (term or "").lower())
            t = re.sub(r"^(grade|stage)", "", t)
            if not t:
                return None
            if t in scale:
                return scale[t]
            grade_warnings.append(
                f"{label} '{term}' not recognised - Child-Pugh left incomplete "
                f"(use: {_CP_HINTS[label.split()[0]]})."
            )
            return None

        ascites_p = grade_term(ascites, _CP_ASCITES, "ascites grade")
        enceph_p = grade_term(encephalopathy, _CP_ENCEPHALOPATHY, "encephalopathy grade")
        pt_p = pts(pt_seconds, [4, 6], [1, 2, 3]) if pt_seconds else None

        components = {"bilirubin": bili_p, "INR": inr_p,
                      "ascites": ascites_p, "encephalopathy": enceph_p}
        if alb_p:
            components["albumin"] = alb_p
        elif pt_p:
            components["PT_prothrombin_time"] = pt_p
        known = [v for v in components.values() if isinstance(v, int)]

        childpugh = None
        cls_letter = None
        if len(known) == 5:
            total_cp = sum(known)
            childpugh = total_cp
            cls_letter = "A" if total_cp <= 6 else "B" if total_cp <= 9 else "C"

        class_note = ("A (5-6): well-compensated; B (7-9): significant functional compromise; "
                      "C (10-15): decompensated disease")
        result["data"] = {
            "meld_original": meld,
            "meld_na_2016": meld_na,
            "meld_interpretation": ("low 3-mo mortality" if meld_na <= 15 else
                                    "intermediate" if meld_na <= 25 else "high 3-mo mortality"),
            "child_pugh_points": childpugh,
            "child_pugh_class": cls_letter,
            "child_pugh_components": components,
            "child_pugh_class_note": class_note,
        }
        result["status"] = "success"
        summary = f"MELD-Na {meld_na}"
        if cls_letter:
            summary += f"; Child-Pugh {cls_letter} ({childpugh} pts)"
        elif childpugh is None:
            summary += "; Child-Pugh incomplete (need ascites/encephalopathy grades + albumin or PT)"
        result["summary"] = summary
        result["warnings"].extend(_BANNER + [
            "Creatinine capped at 4 mg/dL and sodium clamped 125-137 per OPTN policy.",
        ] + grade_warnings)
    except ValueError as ve:
        result["summary"] = f"Input out of range: {ve}"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="liver_scores",
        description="Liver disease severity: MELD-Na (2016) plus Child-Pugh class (bilirubin, INR, creatinine, sodium, ascites/encephalopathy grades, albumin or PT).",
        domain="healthcare",
        requires_input=["bilirubin_mg_dl", "inr", "creatinine_mg_dl", "sodium_mmol_l"],
        produces="artifact",
        func=_liver_scores,
    )
)


# ── QT correction ──────────────────────────────────────────────
def _qt_correction(qt_ms: int = 0, heart_rate_bpm: int = 0, sex: str = "", **kwargs) -> dict[str, Any]:
    """QTc via Bazett, Fridericia, Framingham and Hodges with sex-aware cutoffs."""
    result = _result("qt_correction")
    try:
        qt = _num(qt_ms, "qt_ms", 200, 700)
        hr = _num(heart_rate_bpm, "heart_rate", 25, 250)
        rr_s = 60.0 / hr

        bazett = qt / math_sqrt(rr_s)
        frid = qt / (rr_s ** (1 / 3))
        fram = qt + 154 * (1 - rr_s)
        hodges = qt + 1.75 * (hr - 60)

        sex_s = (sex or "").strip().lower()
        female = sex_s.startswith("f")
        # AHA/ACC cutoffs: >450 ms (men), >470 ms (women); >=500 ms is marked prolongation
        abnormal_cut = 470 if female else 450
        if not sex_s:
            notes = ["Sex not provided - male cutoff (450 ms) applied; the female cutoff is 470 ms."]
        elif not female and not sex_s.startswith("m"):
            notes = [f"Sex '{sex}' not recognised - male cutoff applied."]
        else:
            notes = []
        values = {
            "bazett": round(bazett), "fridericia": round(frid),
            "framingham": round(fram), "hodges": round(hodges),
        }
        flagged = [k for k, v in values.items() if v > abnormal_cut]
        marked = [k for k, v in values.items() if v >= 500]
        result["data"] = {
            "inputs": {"qt_ms": qt, "hr_bpm": hr, "sex": sex_s or None},
            "rr_interval_s": round(rr_s, 3),
            "qtc_ms": values,
            "abnormal_threshold_used": abnormal_cut,
            "methods_flagged_long_qt": flagged,
            "methods_over_500ms": marked,
            "consensus": ("marked prolongation (>=500 ms)" if len(marked) >= 3
                          else "prolonged by most methods" if len(flagged) >= 3
                          else "borderline" if flagged else "within threshold"),
        }
        result["status"] = "success"
        result["summary"] = (
            f"QTc: Bazett {values['bazett']} | Fridericia {values['fridericia']} "
            f"| Framingham {values['framingham']} | Hodges {values['hodges']} ms -> {result['data']['consensus']}"
        )
        result["warnings"].extend(_BANNER + [
            "Bazett over-corrects at tachycardia and under-corrects at bradycardia - prefer Fridericia/Framingham at extremes.",
        ] + notes)
    except ValueError as ve:
        result["summary"] = f"Input out of range: {ve}"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


def math_sqrt(x: float) -> float:
    return x ** 0.5


register_tool(
    ToolMeta(
        name="qt_correction",
        description="QT correction four ways (Bazett, Fridericia, Framingham, Hodges) with sex-aware prolonged-QT thresholds.",
        domain="healthcare",
        requires_input=["qt_ms", "heart_rate_bpm"],
        produces="artifact",
        func=_qt_correction,
    )
)


# ── AF stroke/bleed scores ─────────────────────────────────────
def _af_risk_scores(age: int = 0, sex: str = "", chf: bool = False, hypertension: bool = False,
                    diabetes: bool = False, stroke_tia_history: bool = False,
                    vascular_disease: bool = False, bleeding_history: bool = False,
                    labile_inr: bool = False, renal_disease: bool = False,
                    liver_disease: bool = False, antiplatelet_or_nsaids: bool = False,
                    alcohol_excess: bool = False, **kwargs) -> dict[str, Any]:
    """CHA2DS2-VASc stroke risk and HAS-BLED bleeding score inputs."""
    result = _result("af_risk_scores")
    try:
        age_v = _num(age, "age", 18, 120)
        sex_s = (sex or "").strip().lower()
        female = sex_s.startswith("f")
        notes = []
        if not sex_s:
            notes.append("Sex not provided - scored without the female category point.")
        elif not female and not sex_s.startswith("m"):
            notes.append(f"Sex '{sex}' not recognised - scored as male.")

        # CHA2DS2-VASc: CHF 1, HTN 1, DM 1, stroke/TIA/TE 2, vascular 1, age 65-74 1, >=75 2, female 1
        stroke_pts = 2 * int(stroke_tia_history)
        age_pts = 2 if age_v >= 75 else 1 if age_v >= 65 else 0
        sex_cat = 1 if female else 0
        cha2ds2 = int(chf) + int(hypertension) + int(diabetes) + stroke_pts \
            + int(vascular_disease) + age_pts + sex_cat
        non_sex = cha2ds2 - sex_cat

        # HAS-BLED (Pisters 2010): HTN, renal, liver, stroke, bleeding, labile INR, age>65, drugs, alcohol
        has_bled_components = {
            "hypertension_uncontrolled": int(hypertension), "renal_disease": int(renal_disease),
            "liver_disease": int(liver_disease), "stroke": int(stroke_tia_history),
            "bleeding_history": int(bleeding_history), "labile_inr": int(labile_inr),
            "age_over_65": int(age_v > 65), "antiplatelet_or_nsaids": int(antiplatelet_or_nsaids),
            "alcohol_excess": int(alcohol_excess),
        }
        hbled = sum(has_bled_components.values())
        bleed_specific = any((bleeding_history, labile_inr, renal_disease, liver_disease,
                              antiplatelet_or_nsaids, alcohol_excess))

        if female and non_sex == 0:
            stroke_risk = "low - female sex is the only point; OAC generally not needed"
        elif non_sex >= 2:
            stroke_risk = "high - OAC recommended"
        elif non_sex == 1:
            stroke_risk = "moderate - OAC should be considered"
        else:
            stroke_risk = "low - OAC generally not needed"
        bleed_note = ("high bleeding risk - caution & correctable factors review" if hbled >= 3
                      else "moderate/low bleeding risk")

        result["data"] = {
            "cha2ds2_vasc": cha2ds2,
            "cha2ds2_vasc_non_sex_score": non_sex,
            "cha2ds2_components": {"CHF": int(chf), "hypertension": int(hypertension),
                                   "diabetes": int(diabetes),
                                   "stroke_TIA_thromboembolism": stroke_pts,
                                   "vascular": int(vascular_disease),
                                   "age_points": age_pts, "sex_category_female": sex_cat},
            "stroke_risk_band": stroke_risk,
            "has_bled": hbled,
            "has_bled_components": has_bled_components,
            "has_bled_specific_inputs_provided": bleed_specific,
            "bleed_risk_band": bleed_note,
        }
        result["status"] = "success"
        result["summary"] = (
            f"CHA2DS2-VASc {cha2ds2} ({stroke_risk.split(' - ')[0]}); "
            f"HAS-BLED {hbled} ({bleed_note.split(' - ')[0]})"
        )
        result["warnings"].extend(_BANNER + [
            "Scores inform guideline discussions (e.g. ESC/AHA AF management); they are not prescriptions.",
            "HAS-BLED 'hypertension' means uncontrolled BP (SBP >160 mmHg); a high HAS-BLED is a reason "
            "to correct modifiable bleeding risk factors, not to withhold anticoagulation.",
        ] + notes)
        if not bleed_specific:
            result["warnings"].append(
                "No HAS-BLED-specific inputs given (bleeding_history, labile_inr, renal_disease, "
                "liver_disease, antiplatelet_or_nsaids, alcohol_excess) - score reflects shared inputs only."
            )
    except ValueError as ve:
        result["summary"] = f"Input out of range: {ve}"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="af_risk_scores",
        description=("Atrial-fibrillation decision support: CHA2DS2-VASc stroke score + HAS-BLED bleeding "
                     "score from risk booleans (incl. bleeding_history, labile_inr, renal/liver disease, "
                     "antiplatelet_or_nsaids, alcohol_excess)."),
        domain="healthcare",
        requires_input=["age"],
        produces="artifact",
        func=_af_risk_scores,
    )
)


# ── Opioid MME (CDC 2022) ──────────────────────────────────────
# CDC Clinical Practice Guideline for Prescribing Opioids for Pain - United States, 2022
# (MMWR Recomm Rep 2022;71[RR-3], Table): MME/day = mg/day x factor (fentanyl: mcg/hr x 2.4)
_MME_FACTORS = {
    "codeine": 0.15, "fentanyl_transdermal": 2.4, "hydrocodone": 1.0,
    "hydromorphone": 5.0, "methadone": 4.7, "morphine": 1.0,
    "oxycodone": 1.5, "oxymorphone": 3.0, "tapentadol": 0.4, "tramadol": 0.2,
}
# Brand, salt and combination names -> opioid component (dose = opioid mg, not total tablet mg)
_MME_ALIASES = {
    "fentanyl": "fentanyl_transdermal", "fentanyl_patch": "fentanyl_transdermal",
    "duragesic": "fentanyl_transdermal", "fentanyl_transdermal_mcg_hr": "fentanyl_transdermal",
    "fentanyl_transdermal_ug_hr": "fentanyl_transdermal",  # legacy key
    "percocet": "oxycodone", "endocet": "oxycodone", "oxycodone_acetaminophen": "oxycodone",
    "norco": "hydrocodone", "vicodin": "hydrocodone", "lortab": "hydrocodone",
    "hydrocodone_acetaminophen": "hydrocodone", "hydrocodone_bitartrate": "hydrocodone",
    "dilaudid": "hydromorphone", "hydromorphone_hcl": "hydromorphone",
    "morphine_sulfate": "morphine", "ms_contin": "morphine", "kadian": "morphine",
    "opana": "oxymorphone", "dolophine": "methadone", "codeine_phosphate": "codeine",
    "tramadol_hcl": "tramadol", "ultram": "tramadol", "nucynta": "tapentadol",
    "oxycontin": "oxycodone",
}
# Partial mu-agonists: excluded from CDC MME tables (ceiling effect) - never counted
_MME_EXCLUDED = {"buprenorphine", "suboxone", "butrans", "temgesic", "belbuca"}
# Non-oral routes: the CDC table only covers oral/transdermal dosing
_MME_PARENTERAL = {"iv", "intravenous", "im", "intramuscular", "sc", "subq", "subcutaneous", "parenteral",
                   "epidural", "intrathecal", "infusion", "intranasal", "inhaled", "rectal", "sl", "sublingual",
                   "buccal", "transmucosal"}

_MME_FREQ = (
    r"(?:(?:once|twice|three|four|five|six|seven|eight|\d+)\s+times\s+(?:a\s+|per\s+)?(?:day|daily)\b"
    r"|(?:once|twice|three|four|five|six|seven|eight|\d+)\s+(?:a\s+|per\s+)?(?:day|daily)\b"
    r"|(?:every|q)\.?\s*\d+(?:\.\d+)?\s*\.?\s*(?:hours?|hrs?|h)\b\.?"
    r"|(?:qd|qday|bid|tid|qid|qhs|nocte|nightly|daily)\b"
    r"|\d+\s*(?:x|times)\s*(?:/|per\s+)?(?:day|daily)?\b"
    r"|\d+\s*(?:/|per\s+)\s*(?:day|daily)\b"
    r"|x\s*\d+\s*(?:/|per\s+)?(?:day|daily)?"
    r"|at\s+night\b)"
)
# Route words ('2 mg IV q4h'): oral routes pass, non-oral ones are rejected below
_MME_ROUTE = (
    r"iv|im|sc|subq|subcut(?:aneous)?|intravenous|intramuscular|parenteral|po|oral|sl|sublingual|pr|rectal"
    r"|epidural|intrathecal|infusion|intranasal|inhaled|buccal|transmucosal|transdermal|topical|per\s+os"
)
_MME_ENTRY_RE = re.compile(
    r"^\s*(?P<drug>[A-Za-z][A-Za-z ./+&_]*?)\s*(?:[:=]\s*|\s+)"  # drug, then ':' or space
    r"(?P<dose>\d+(?:\.\d+)?)(?P<combo>/\d+)?"                    # '5/325' keeps the opioid mg
    r"\s*(?P<unit>mcg|ug|µg|μg|mg)?\s*(?:tablets?|tabs?|capsules?|caps?|doses?|patch)?"
    r"\s*(?P<per>/\s*(?:hours?|hrs?|h|day|d)\b|per\s*(?:hours?|hrs?|day)\b)?"
    rf"(?:\s+(?P<route>{_MME_ROUTE}\b))?(?:[\s,]+(?P<freq>{_MME_FREQ}))?"
    rf"(?:\s+(?P<prn>prn|as\s+needed|pm\b))?(?:\s+(?P<route2>{_MME_ROUTE}\b))?"
    r"\s*(?:[:=]\s*(?P<factor>\d+(?:\.\d+)?))?\s*$",
    re.IGNORECASE,
)
_WORD_NUM = {"once": 1, "twice": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
_FREQ_ABBR = {"qd": 1, "qday": 1, "qhs": 1, "nocte": 1, "nightly": 1, "at night": 1, "bid": 2, "tid": 3, "qid": 4}


def _doses_per_day(freq: str) -> float:
    """'q6h' -> 4, 'twice daily' -> 2, 'x3' -> 3 (interval or count per day)."""
    f = " ".join(re.sub(r"(?<!\d)\.|\.(?!\d)", "", freq.lower()).split())
    m = re.fullmatch(r"(?:every|q)\s*(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hours?)", f)
    if m:
        return 24.0 / float(m.group(1))
    m = re.search(r"once|twice|three|four|five|six|seven|eight|\d+", f)
    if m:
        return float(_WORD_NUM.get(m.group(0), m.group(0)))
    return float(_FREQ_ABBR.get(f, 1))


def _mme_drug_key(drug: str) -> tuple[str | None, str | None]:
    """Resolve a free-text drug name to (CDC table key, excluded partial-agonist key)."""
    key = re.sub(r"[\s\-+/&.]+", "_", drug.strip().lower()).strip("_")
    while len(key) >= 4:
        if key in _MME_EXCLUDED:
            return None, key
        if key in _MME_FACTORS:
            return key, None
        alias = _MME_ALIASES.get(key)
        if alias:
            return alias, None
        if "_" not in key:
            break
        key = key.rsplit("_", 1)[0]  # drop a trailing salt/formulation token ('oxycodone_hcl')
    return None, None


def _opioid_mme(entries: str = "", **kwargs) -> dict[str, Any]:
    """Total oral morphine milligram equivalents per day (MME/day) across opioid entries.

    entries (one per line or ';'): "<drug> <dose> [mg|mcg/hr] [frequency]" or
    "<drug>:<mg_per_day>[:<factor>]" for drugs outside the CDC table, e.g.
    "oxycodone 5 mg q6h", "norco 10/325 bid", "fentanyl patch 25 mcg/hr", "oxycodone:40".
    Without a frequency a dose is read as the daily amount; methadone uses the single
    CDC 2022 factor (4.7).
    """
    result = _result("opioid_mme")
    text = entries or (kwargs.get("question") or "")
    if not text.strip():
        result["summary"] = 'Provide entries like "oxycodone 40 mg/day; morphine 15 mg bid".'
        return result

    total = 0.0
    rows, errors, once_daily = [], [], []
    for chunk in re.split(r"[;\n]+", text.strip()):
        chunk = chunk.strip().rstrip(",")
        if not chunk:
            continue
        m = _MME_ENTRY_RE.match(chunk)
        if not m:
            errors.append(f"{chunk} (expected '<drug> <dose> [mg] [frequency]' or '<drug>:<mg_per_day>')")
            continue
        try:
            dose = _num(m["dose"], "dose", 0, 5000)
        except ValueError as ve:
            errors.append(f"{chunk} ({ve})")
            continue

        canon, excluded = _mme_drug_key(m["drug"])
        tokens = set(re.split(r"[\s\-+/&.]+", m["drug"].lower()))
        if m["route"] or m["route2"]:
            tokens.add((m["route"] or m["route2"]).lower())
        routes = tokens & _MME_PARENTERAL
        if routes and not m["factor"]:
            errors.append(f"{chunk} (non-oral route '{' '.join(sorted(routes))}': CDC oral factors do not "
                          "apply - supply an explicit factor '<drug>:<mg_per_day>:<factor>')")
            continue
        unit = (m["unit"] or "").lower()
        per = " ".join((m["per"] or "").lower().split())
        per_day, notes = 1.0, []
        is_fentanyl = canon == "fentanyl_transdermal"
        if is_fentanyl:
            unit_out = "mcg/hr"  # delivered continuously - a schedule does not apply
            if m["freq"]:
                notes.append("frequency ignored for transdermal fentanyl (dose is mcg/hr)")
        else:
            if unit in ("mcg", "ug", "µg", "μg"):
                dose /= 1000.0
                notes.append("dose converted from mcg to mg")
            unit_out = "mg"
            per_day_dose = "day" in per or re.fullmatch(r"/\s*d", per) is not None
            if not per_day_dose:
                per_day = _doses_per_day(m["freq"]) if m["freq"] else 1.0
                if not m["freq"]:
                    once_daily.append(chunk)
                    if m["combo"]:
                        notes.append(f"combination strength '{m['dose']}{m['combo']}' read as {m['dose']} mg "
                                     "once daily (no frequency given) - add a frequency (e.g. q6h) for a daily total")
                    elif m["prn"]:
                        notes.append("as-needed dose without a frequency - counted once per day (a minimum)")
                    else:
                        notes.append("no frequency given - counted as one dose per day (a minimum estimate)")
            if "h" in per.replace("hrs", "h") and not per_day_dose:
                notes.append("per-hour dose counted as the hourly rate (not a validated oral conversion)")

        if excluded:
            rows.append({"entry": chunk, "drug": excluded, "conversion_factor": None, "mme_day": None,
                         "note": "excluded from MME totals (partial mu-agonist, ceiling effect)"})
            result["warnings"].append(
                f"{excluded} is not counted: CDC excludes buprenorphine from MME tables and totals."
            )
            continue
        if canon:
            factor = _MME_FACTORS[canon]
        elif m["factor"]:
            try:
                factor = _num(m["factor"], "factor", 0.05, 30)
            except ValueError as ve:
                errors.append(f"{chunk} ({ve})")
                continue
            notes.append("user-supplied factor (drug not in the CDC table)")
        else:
            errors.append(f"{chunk} (unknown drug - supply an explicit factor, "
                          f"e.g. '{m['drug'].strip()}:{m['dose']}:<factor>')")
            continue

        amount = dose * per_day
        mme = amount * factor
        total += mme
        rows.append({
            "entry": chunk, "drug": canon or m["drug"].strip(),
            "dose_per_administration": dose, "unit": unit_out,
            "doses_per_day": None if is_fentanyl else per_day,
            "amount_per_day": round(amount, 3),
            "conversion_factor": factor, "mme_day": round(mme, 1),
            **({"note": "; ".join(notes)} if notes else {}),
        })

    # Bands follow the CDC 2022 guideline text (risk rises continuously; no threshold is rigid)
    if total >= 100:
        band, guidance = ">=100 MME/day", (
            "high risk - overdose risk ~2-8.9x vs <20 MME/day; reassess, offer naloxone, avoid escalation"
        )
    elif total >= 50:
        band, guidance = "50-99 MME/day", (
            "pause and reassess benefits/risks before any increase; overdose risk ~1.9-4.6x vs <20 MME/day"
        )
    else:
        band, guidance = ("20-49 MME/day" if total >= 20 else "<20 MME/day"), "lowest risk band"
    result["data"] = {
        "lines_parsed": len(rows),
        "errors": errors,
        "total_mme_per_day": round(total, 1) if rows else None,
        "cdc_2022_risk_band": band if rows else None,
        "risk_guidance": guidance if rows else None,
        "breakdown": rows,
        "conversion_source": ("CDC Clinical Practice Guideline for Prescribing Opioids for Pain - "
                              "United States, 2022 (MMWR Recomm Rep 2022;71[RR-3]), Table"),
    }
    result["status"] = "success" if rows else "error"
    if rows:
        result["summary"] = f"Total MME/day: {total:.1f} ({band}; {guidance})"
        result["warnings"].extend(_BANNER + [
            "Overdose-risk surveillance only: never use MME totals to convert between opioids "
            "(incomplete cross-tolerance) or for opioid-use-disorder dosing; no threshold removes risk "
            "and none justifies an abrupt taper or discontinuation.",
            "Use particular caution with methadone (long, variable half-life) and transdermal fentanyl "
            "(mcg/hr; heat-dependent absorption).",
        ])
        if errors:
            result["warnings"].append(f"{len(errors)} entry(ies) not counted: {'; '.join(errors)}")
        if once_daily:
            result["warnings"].append(
                f"No frequency given for {len(once_daily)} entry(ies) ({'; '.join(once_daily)}) - each is "
                "counted as one dose per day, so the total is a minimum, not the patient's daily intake."
            )
    elif errors:
        result["summary"] = f"No valid entries: {'; '.join(errors)[:300]}"
    else:
        result["status"] = "abstain"
        result["data"] = {}
        result["summary"] = 'Provide entries like "oxycodone 40 mg/day; morphine 15 mg bid".'
    return result


register_tool(
    ToolMeta(
        name="opioid_mme",
        description=("CDC-2022 morphine milligram equivalents per day from entries such as "
                     "'oxycodone 40 mg/day', 'norco 5/325 q6h', 'fentanyl patch 25 mcg/hr' or "
                     "'oxycodone:40' (drugs outside the CDC table need 'name:mg_per_day:factor')."),
        domain="healthcare",
        requires_input=["entries"],
        produces="artifact",
        func=_opioid_mme,
    )
)
