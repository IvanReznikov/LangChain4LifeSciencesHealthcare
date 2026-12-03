"""Tests for clinical calculators (offline, exact formulas) + health-system APIs."""

import pytest

from conftest import assert_schema

import langgraph_app.tools.clinical_calculators as calc
import langgraph_app.tools.health_system_tools as hst


class TestRenalFunction:
    def test_cockcroft_gault_reference_value(self):
        # 40yo female, 70 kg, SCr 1.0 -> CrCl = (100*70*0.85)/(72*1.0) = 82.6
        r = assert_schema(
            calc._renal_function(age_years=40, sex="female",
                                 serum_creatinine_mg_dl=1.0, weight_kg=70),
            "success", "renal_function",
        )
        assert abs(r["data"]["cockcroft_gault_crcl_ml_min"] - 82.6) < 0.2

    def test_ckd_epi_2021_female_scr1(self):
        r = assert_schema(
            calc._renal_function(age_years=40, sex="female", serum_creatinine_mg_dl=1.0),
            "success", "renal_function",
        )
        egfr = r["data"]["ckd_epi_2021_egfr_ml_min_173"]
        assert 68 <= egfr <= 80, f"CKD-EPI 2021 female Scr1.0 age40 expected ~73, got {egfr}"
        assert r["data"]["kdigo_gfr_category"].startswith("G2")

    def test_low_egfr_staging(self):
        r = assert_schema(
            calc._renal_function(age_years=70, sex="male", serum_creatinine_mg_dl=3.5),
            "success", "renal_function",
        )
        cat = r["data"]["kdigo_gfr_category"]
        assert cat.startswith(("G4", "G3b")), f"expected advanced CKD stage, got {cat}"


class TestLiverScores:
    def test_meld_na_bounds_and_keys(self):
        r = assert_schema(
            calc._liver_scores(bilirubin_mg_dl=2.0, inr=1.5, creatinine_mg_dl=1.5,
                               sodium_mmol_l=130, ascites="mild", encephalopathy="none",
                               albumin_g_dl=3.0),
            "success", "liver_scores",
        )
        d = r["data"]
        assert 6 <= d["meld_na_2016"] <= 40
        assert 6 <= d["meld_original"] <= 40
        assert d["meld_na_2016"] >= d["meld_original"] - 1  # low Na raises score
        assert d["child_pugh_class"] in ("A", "B", "C")
        assert set(d["child_pugh_components"]) == {"bilirubin", "INR", "ascites",
                                                  "encephalopathy", "albumin"}

    def test_high_meld(self):
        r = assert_schema(
            calc._liver_scores(bilirubin_mg_dl=8, inr=2.8, creatinine_mg_dl=4,
                               sodium_mmol_l=125, dialysis_sessions=2,
                               ascites="severe", encephalopathy="grade3",
                               albumin_g_dl=2.0),
            "success", "liver_scores",
        )
        assert 38 <= r["data"]["meld_na_2016"] <= 40
        assert r["data"]["child_pugh_class"] == "C"

    def test_unrecognised_grade_leaves_child_pugh_incomplete(self):
        r = assert_schema(
            calc._liver_scores(bilirubin_mg_dl=3, inr=2.0, creatinine_mg_dl=1.0, sodium_mmol_l=135,
                               ascites="lots of fluid", encephalopathy="none", albumin_g_dl=2.9),
            "success", "liver_scores",
        )
        assert r["data"]["child_pugh_class"] is None
        assert r["data"]["child_pugh_components"]["ascites"] is None
        assert any("ascites grade 'lots of fluid' not recognised" in w for w in r["warnings"])

    def test_grade_spellings_normalise(self):
        base = dict(bilirubin_mg_dl=3, inr=2.0, creatinine_mg_dl=1.0, sodium_mmol_l=135, albumin_g_dl=2.9)
        # encephalopathy grade 1-2 = 2 pts, grade 3-4 = 3 pts; ascites mild = 2, severe = 3
        for term, ascites_pts in (("grade 2", 3), ("Grade III", 3), ("trace", 2), ("moderate to severe", 3)):
            r = calc._liver_scores(ascites=term, encephalopathy="Stage II", **base)
            assert r["data"]["child_pugh_components"]["ascites"] == ascites_pts, term
            assert r["data"]["child_pugh_components"]["encephalopathy"] == 2, term
        r = calc._liver_scores(ascites="mild", encephalopathy="grade 4", **base)
        assert r["data"]["child_pugh_components"]["encephalopathy"] == 3


class TestQTCorrection:
    def test_hr60_all_equal_400(self):
        # QT 400 ms at HR 60 -> RR = 1 s -> all corrections return ~400
        r = assert_schema(calc._qt_correction(qt_ms=400, heart_rate_bpm=60), "success", "qt_correction")
        v = r["data"]["qtc_ms"]
        for k, expected in [("bazett", 400), ("fridericia", 400), ("framingham", 400), ("hodges", 400)]:
            assert v[k] == pytest.approx(expected, abs=2)

    def test_bazett_overcorrects_tachycardia(self):
        r = assert_schema(calc._qt_correction(qt_ms=380, heart_rate_bpm=120), "success", "qt_correction")
        v = r["data"]["qtc_ms"]
        assert v["bazett"] > v["fridericia"], "Bazett must exceed Fridericia at tachycardia"

    def test_sex_threshold_used(self):
        female = calc._qt_correction(qt_ms=480, heart_rate_bpm=60, sex="female")
        male = calc._qt_correction(qt_ms=480, heart_rate_bpm=60, sex="male")
        assert female["data"]["abnormal_threshold_used"] == 470

    def test_missing_sex_warns_about_default_cutoff(self):
        r = assert_schema(calc._qt_correction(qt_ms=480, heart_rate_bpm=60), "success", "qt_correction")
        assert r["data"]["abnormal_threshold_used"] == 450
        assert any("Sex not provided" in w for w in r["warnings"])
        r = assert_schema(calc._qt_correction(qt_ms=480, heart_rate_bpm=60, sex="unknown"), "success", "qt_correction")
        assert any("not recognised" in w for w in r["warnings"])
        assert not any("Sex not provided" in w for w in r["warnings"])

    def test_marked_prolongation_at_500ms(self):
        r = assert_schema(calc._qt_correction(qt_ms=520, heart_rate_bpm=60, sex="female"), "success", "qt_correction")
        assert r["data"]["methods_over_500ms"] == ["bazett", "fridericia", "framingham", "hodges"]
        assert r["data"]["consensus"].startswith("marked prolongation")


class TestAFRiskScores:
    def test_chads2vasc_reference(self):
        # 74yo male + HTN + DM -> 1(age) + 1(HTN) + 1(DM) = 3
        r = assert_schema(
            calc._af_risk_scores(age=74, sex="male", hypertension=True, diabetes=True),
            "success", "af_risk_scores",
        )
        assert r["data"]["cha2ds2_vasc"] == 3
        assert r["data"]["has_bled"] == 2  # HTN + age>65

    def test_high_risk_bands(self):
        r = assert_schema(
            calc._af_risk_scores(age=80, sex="female", stroke_tia_history=True,
                                 hypertension=True, bleeding_history=True),
            "success", "af_risk_scores",
        )
        assert r["data"]["cha2ds2_vasc"] == 6  # age>=75 (2) + female (1) + stroke (2) + HTN (1)
        assert r["data"]["stroke_risk_band"].startswith("high")
        assert r["data"]["has_bled"] == 4

    def test_stroke_or_tia_counts_two_points(self):
        # The 'S2' in CHA2DS2-VASc: prior TIA alone in a 50yo man is score 2 -> OAC recommended
        r = assert_schema(
            calc._af_risk_scores(age=50, sex="male", stroke_tia_history=True), "success", "af_risk_scores",
        )
        assert r["data"]["cha2ds2_vasc"] == 2
        assert r["data"]["cha2ds2_components"]["stroke_TIA_thromboembolism"] == 2
        assert r["data"]["stroke_risk_band"].startswith("high")

    def test_female_only_point_is_low_risk(self):
        r = assert_schema(calc._af_risk_scores(age=60, sex="female"), "success", "af_risk_scores")
        assert r["data"]["cha2ds2_vasc"] == 1
        assert r["data"]["cha2ds2_vasc_non_sex_score"] == 0
        assert r["data"]["stroke_risk_band"].startswith("low")

    def test_has_bled_specific_inputs_in_signature(self):
        r = assert_schema(
            calc._af_risk_scores(age=70, sex="male", hypertension=True, bleeding_history=True,
                                 labile_inr=True, renal_disease=True, antiplatelet_or_nsaids=True),
            "success", "af_risk_scores",
        )
        assert r["data"]["has_bled"] == 6  # HTN, bleeding history, labile INR, renal, age>65, antiplatelet
        assert r["data"]["has_bled"] == sum(r["data"]["has_bled_components"].values())
        assert r["data"]["has_bled_specific_inputs_provided"] is True
        assert not any("HAS-BLED-specific inputs" in w for w in r["warnings"])

    def test_missing_sex_and_has_bled_inputs_are_flagged(self):
        r = assert_schema(calc._af_risk_scores(age=70, hypertension=True), "success", "af_risk_scores")
        assert any("Sex not provided" in w for w in r["warnings"])
        assert any("HAS-BLED-specific inputs" in w for w in r["warnings"])
        assert r["data"]["has_bled_specific_inputs_provided"] is False


class TestOpioidMME:
    # Factors: CDC Clinical Practice Guideline for Prescribing Opioids for Pain - US, 2022 (MMWR 71(RR-3))
    def test_oxycodone_40_is_60_mme(self):
        r = assert_schema(ex_entry("oxycodone:40"), "success", "opioid_mme")
        assert abs(r["data"]["total_mme_per_day"] - 60.0) < 0.01

    def test_tramadol_200_is_40_mme(self):
        r = assert_schema(ex_entry("tramadol:200"), "success", "opioid_mme")
        assert abs(r["data"]["total_mme_per_day"] - 40.0) < 0.01  # 0.2 in the 2022 table (0.1 in 2016)

    def test_combined_total(self):
        r = assert_schema(ex_entry("oxycodone:40; tramadol:200"), "success", "opioid_mme")
        assert abs(r["data"]["total_mme_per_day"] - 100.0) < 0.01
        assert r["data"]["cdc_2022_risk_band"].startswith(">=100")

    def test_unknown_drug_requires_factor(self):
        r = assert_schema(ex_entry("kryptonite:10"), "error", "opioid_mme")
        assert r["data"]["errors"]
        assert r["data"]["total_mme_per_day"] is None  # no fake '0.0 / low risk' band on failure
        assert r["data"]["cdc_2022_risk_band"] is None

    def test_methadone_single_cdc_factor(self):
        # 2022 table: one factor (4.7), not the old tiered scheme
        r = assert_schema(ex_entry("methadone:30"), "success", "opioid_mme")
        assert abs(r["data"]["total_mme_per_day"] - 141.0) < 0.01
        assert r["data"]["breakdown"][0]["conversion_factor"] == 4.7

    def test_hydromorphone_factor_is_5(self):
        r = assert_schema(ex_entry("hydromorphone 2 mg q6h"), "success", "opioid_mme")
        assert abs(r["data"]["total_mme_per_day"] - 40.0) < 0.01  # 2 mg x 4 doses x 5.0 (4.0 in the 2016 table)

    def test_space_separated_preset_and_frequency(self):
        r = assert_schema(ex_entry("oxycodone 30; hydrocodone 20"), "success", "opioid_mme")
        assert abs(r["data"]["total_mme_per_day"] - 65.0) < 0.01
        # without a frequency each entry counts once per day: the total is flagged as a minimum
        assert any("No frequency given for 2 entry(ies)" in w and "minimum" in w for w in r["warnings"])
        assert all("no frequency given" in row["note"] for row in r["data"]["breakdown"])
        r = assert_schema(ex_entry("oxycodone 10 mg BID"), "success", "opioid_mme")
        assert r["data"]["breakdown"][0]["doses_per_day"] == 2
        assert abs(r["data"]["total_mme_per_day"] - 30.0) < 0.01
        assert not any("No frequency given" in w for w in r["warnings"])

    def test_curated_example_is_a_realistic_schedule(self):
        from langgraph_app.tools.registry import TOOL_EXAMPLES

        r = assert_schema(ex_entry(TOOL_EXAMPLES["opioid_mme"]["entries"]), "success", "opioid_mme")
        # oxycodone 5 mg x 4 x 1.5 + hydrocodone 10 mg x 4 x 1.0
        assert abs(r["data"]["total_mme_per_day"] - 70.0) < 0.01
        assert r["data"]["cdc_2022_risk_band"] == "50-99 MME/day"
        assert [row["doses_per_day"] for row in r["data"]["breakdown"]] == [4.0, 4.0]
        assert not any("No frequency given" in w for w in r["warnings"])

    def test_combination_strength_uses_opioid_mg(self):
        # CDC's own example: hydrocodone 5/acetaminophen 325 four times a day = 20 MME/day
        r = assert_schema(ex_entry("norco 5/325 q6h"), "success", "opioid_mme")
        assert abs(r["data"]["total_mme_per_day"] - 20.0) < 0.01
        assert r["data"]["breakdown"][0]["drug"] == "hydrocodone"
        # a combination strength without a frequency is flagged rather than silently multiplied
        r = assert_schema(ex_entry("percocet 5/325"), "success", "opioid_mme")
        assert "once daily" in r["data"]["breakdown"][0]["note"]

    def test_transdermal_fentanyl_is_mcg_per_hour(self):
        r = assert_schema(ex_entry("fentanyl patch 25 mcg/hr"), "success", "opioid_mme")
        assert abs(r["data"]["total_mme_per_day"] - 60.0) < 0.01  # 25 mcg/hr x 2.4
        r = assert_schema(ex_entry("fentanyl 50 mcg/hr q72h"), "success", "opioid_mme")
        assert abs(r["data"]["total_mme_per_day"] - 120.0) < 0.01  # patch schedule is not a frequency

    def test_buprenorphine_is_excluded_not_counted(self):
        r = assert_schema(ex_entry("buprenorphine 8 mg/day; oxycodone 40 mg/day"), "success", "opioid_mme")
        assert abs(r["data"]["total_mme_per_day"] - 60.0) < 0.01
        bup = [row for row in r["data"]["breakdown"] if row["drug"] == "buprenorphine"][0]
        assert bup["mme_day"] is None
        assert any("buprenorphine" in w for w in r["warnings"])

    def test_parenteral_route_rejected(self):
        r = assert_schema(ex_entry("dilaudid 2 mg IV q4h"), "error", "opioid_mme")
        assert any("non-oral route" in e for e in r["data"]["errors"])

    def test_warnings_state_surveillance_only(self):
        r = assert_schema(ex_entry("oxycodone:40"), "success", "opioid_mme")
        assert any("never use MME totals to convert" in w for w in r["warnings"])

    def test_empty_or_separator_only_input_abstains(self):
        r = assert_schema(ex_entry("  ;  "), "abstain", "opioid_mme")
        assert r["data"] == {}


def ex_entry(text: str):
    return calc._opioid_mme(entries=text)


@pytest.mark.live
class TestHealthSystemAPIs:
    def test_rxnorm_metformin(self):
        r = assert_schema(hst._rxnorm_resolve(name="metformin"), "success", "rxnorm_resolve")
        assert r["data"]["rxcui"] == "6809"

    def test_label_interaction_warfarin_aspirin(self):
        r = assert_schema(
            hst._drug_interaction_check(drug_a="warfarin", drug_b="aspirin"),
            {"success", "none"}, "drug_interaction_check",
        )
        if r["status"] == "success":
            assert r["data"]["labels_mentioning_b"] >= 1
            assert "aspirin" in r["summary"].lower() or "referenced" in r["summary"].lower()

    def test_recalls_metformin(self):
        r = assert_schema(ex_recall(), {"success", "none"}, "openfda_recalls")

    def recall_helper(): ...

    def test_panelapp_cardiac(self):
        r = assert_schema(hst._panelapp_panels(panel_name="cardiomyopathy"), "success", "panelapp_panels")
        genes = [g["symbol"] for g in r["data"]["genes_returned"]]
        assert any(g in ("MYH7", "LMNA", "TNNT2") for g in genes)

    def test_openprescribing_metformin(self):
        r = assert_schema(
            hst._openprescribing_trends(bnf_code="0202010B0"),
            {"success", "none", "error"}, "openprescribing_trends",
        )
        if r["status"] == "error":
            pytest.skip("OpenPrescribing behind Cloudflare bot protection from this IP")
        if r["status"] == "success":
            assert r["data"]["total_items_all_months"] > 10000


def ex_recall():
    return hst._openfda_recalls(product_term="metformin", limit=5)
