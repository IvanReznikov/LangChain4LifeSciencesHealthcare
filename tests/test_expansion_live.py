"""Live tests for expansion_tools API wrappers."""

import pytest

from conftest import assert_schema

import langgraph_app.tools.expansion_tools as ex


@pytest.mark.live
class TestExpansionAPIs:
    def test_prs_apply_pgs_catalog(self):
        genos = "rsid,genotype\nrs429358,CT\nrs7412,TT"
        r = assert_schema(
            ex._prs_apply_pgs(pgs_id="PGS000013", genotypes=genos),
            {"success", "none"},
            "prs_apply_pgs",
        )
        if r["status"] == "none":
            pytest.skip("PGS scoring-file mirror unreachable from this network")

    def test_target_go_nogo_pcsk9(self):
        r = assert_schema(ex._target_go_nogo(gene="PCSK9"), "success", "target_go_nogo")
        assert r["data"]["verdict"] in ("GO", "NO-GO", "REVIEW")
        assert r["data"]["components"]["genetics"] > 0.3

    def test_cbioportal_studies(self):
        r = assert_schema(ex._cbioportal_studies(keyword="lung"), "success", "cbioportal_studies")
        studies = r["data"]["studies"]
        assert studies and all(s["study_id"] for s in studies)

    def test_clinical_tables_icd10(self):
        r = assert_schema(ex._clinical_tables_search(term="diabetes", db="icd10cm"), "success", "clinical_tables_search")
        codes = [e.get("code", "") for e in r["data"]["entries"]]
        assert codes and any("diabet" in e.get("name", "").lower() for e in r["data"]["entries"])

    def test_rxclass_metformin(self):
        r = assert_schema(ex._rxclass_lookup(drug="metformin"), "success", "rxclass_lookup")
        names = [c["class_name"].lower() for c in r["data"]["classes"]]
        assert any("biguanide" in n or "hypoglycemic" in n or "blood glucose" in n for n in names)

    def test_who_gho_tuberculosis(self):
        r = assert_schema(
            ex._who_gho_indicator(indicator_query="tuberculosis incidence"),
            {"success", "none", "error"},
            "who_gho_indicator",
        )
        if r["status"] == "error":
            pytest.skip("ghoapi.azureedge.net unreachable/blocked from this network")

    @pytest.mark.slow
    def test_device_events_infusion(self):
        r = assert_schema(ex._device_event_signal(device="infusion pump"), "success", "device_event_signal")
        assert r["data"]["total_reports"] > 100

    @pytest.mark.slow
    def test_nih_reporter_crispr(self):
        r = assert_schema(ex._nih_reporter_search(query_text="CRISPR base editing", limit=3), "success", "nih_reporter_search")
        grants = r["data"]["grants"]
        assert grants and grants[0]["title"]
