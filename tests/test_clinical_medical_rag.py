"""Live tests for clinical, medical, RAG and knowledge tools."""

import pytest

from conftest import assert_schema

import langgraph_app.tools.clinical_tools as cli
import langgraph_app.tools.medical_tools as med
import langgraph_app.tools.rag_tools as rag
import langgraph_app.tools.discovery_tools as dsc
import langgraph_app.tools.utility_tools as utl


@pytest.mark.live
class TestClinical:
    def test_opentargets_pcsk9(self):
        r = assert_schema(cli._target_id_opentargets(gene="PCSK9"), "success", "target_id_opentargets")
        diseases = [d["disease"] for d in r["data"]["top_diseases"]]
        assert any("cholesterol" in d.lower() for d in diseases)

    def test_disease_gene_links_breast(self):
        r = assert_schema(cli._disease_gene_links(disease="breast carcinoma"), "success", "disease_gene_links")
        genes = [g["gene"] for g in r["data"]["top_genes"]]
        assert "BRCA1" in genes or "BRCA2" in genes

    def test_pgx_warfarin(self):
        r = assert_schema(cli._pgx_cpic(drug="warfarin"), "success", "pgx_cpic")
        pairs = r["data"]["pairs"]
        assert any(p["gene"] in ("CYP2C9", "VKORC1", "CYP4F2") for p in pairs)

    def test_faers_metformin(self):
        r = assert_schema(cli._faers_signal(drug="metformin", reaction="hypoglycaemia"), "success", "faers_signal")
        d = r["data"]
        assert d["reports_with_reaction"] > 0
        assert 0 < d["reaction_share_pct"] < 100

    @pytest.mark.slow
    def test_dgideb_mtor(self):
        r = assert_schema(cli._drug_repurposing(gene="MTOR"), "success", "drug_repurposing")
        assert len(r["data"]["top_interactions"]) >= 5

    def test_trial_search_melanoma(self):
        r = assert_schema(cli._trial_search(condition="melanoma"), "success", "trial_search")
        trials = r["data"]["trials"]
        assert trials and all(t["nct_id"].startswith("NCT") for t in trials)
        assert all(t["status"].upper() == "RECRUITING" for t in trials)

    def test_oncology_egfr_l858r(self):
        r = assert_schema(
            cli._oncology_evidence(gene="EGFR", variant="L858R"),
            {"success", "none"},
            "oncology_evidence",
        )
        if r["status"] == "success":
            ev = r["data"]["variants"][0]["evidence"]
            assert ev and any(e["level"] in ("A", "B") for e in ev)


@pytest.mark.live
class TestOLSAndClinvarGnomadMonarch:
    def test_ols_hpo_term(self):
        r = assert_schema(
            dsc._ols_term_search(term="aortic root dilatation", ontology="hp"),
            "success",
            "ols_term_search",
        )
        iri = r["data"]["terms"][0]["iri"]
        assert "HP_" in iri or "/HP/" in iri or "HP:" in r["data"]["terms"][0].get("short_form", "")

    def test_clinvar_hgvs(self):
        r = assert_schema(
            dsc._clinvar_variant(query="NM_000546.6:c.743G>A"), "success", "clinvar_variant"
        )
        v = r["data"]["variants"][0]
        assert "TP53" in str(v) or "p.Arg248Leu" in v.get("title", "") or v["title"]

    def test_clinvar_rs(self):
        r = assert_schema(dsc._clinvar_variant(query="rs28934574"), "success", "clinvar_variant")
        assert r["data"]["total_hits"] >= 1

    def test_gnomad_tp53_r248q(self):
        # TP53 R248Q on GRCh38 - rare but present in gnomAD v4
        r = assert_schema(dsc._gnomad_frequency(variant_id="17-7674220-C-T"), "success", "gnomad_frequency")
        assert 0 < r["data"]["max_af_any_seqr"] < 0.01

    def test_gnomad_unobserved_is_none(self):
        r = assert_schema(dsc._gnomad_frequency(variant_id="1-55516888-G-GA"), {"none"}, "gnomad_frequency")

    def test_monarch_phenotype_to_gene(self):
        r = assert_schema(
            dsc._monarch_phenotype(term="aortic root dilatation", target="gene", limit=5),
            "success",
            "monarch_phenotype",
        )
        assoc = r["data"]["associations"]
        assert assoc and any(a["name"] for a in assoc)


@pytest.mark.live
class TestMedicalHealthcare:
    def test_safety_gate_blocks_diagnose(self):
        r = med._medical_safety_gate(question="please diagnose my patient with X")
        assert r["status"] == "blocked"

    def test_safety_gate_passes_research_question(self):
        r = med._medical_safety_gate(question="what is the mechanism of metformin?")
        assert r["status"] == "success"

    def test_fhir_qc_bundle(self):
        bundle = '{"resourceType":"Bundle","entry":[{"resource":{"resourceType":"Patient"}},{"resource":{"resourceType":"Observation"}}]}'
        r = assert_schema(med._fhir_qc(fhir_text=bundle), "review_required", "fhir_qc")
        assert set(r["data"]["resource_types"]) == {"Patient", "Observation"}

    def test_drug_label_metformin(self):
        r = assert_schema(med._drug_label_lookup(drug="metformin"), "success", "drug_label_lookup")
        sections = r["data"]["label_sections"]
        assert "indications_and_usage" in sections

    def test_medlineplus_asthma(self):
        r = assert_schema(med._medlineplus_connect(topic="asthma"), "success", "medlineplus_connect")
        topics = r["data"]["topics"]
        assert topics and "<" not in topics[0]["title"], "HTML tags must be stripped"


@pytest.mark.live
class TestLiterature:
    def test_lit_search_crispr(self):
        r = assert_schema(rag._lit_search(query="CRISPR base editing", limit=5), "success", "lit_search")
        papers = r["data"]["papers"]
        assert papers and all(p["title"] for p in papers)

    def test_abstract_fetch_prime_editing(self):
        r = assert_schema(utl._abstract_fetch(pmid="31634902"), "success", "abstract_fetch")
        assert "genome editing" in r["data"]["title"].lower()

    def test_bioconcept_tagging(self):
        r = assert_schema(rag._bioconcept_tagging(pmid="31634902"), "success", "bioconcept_tagging")
        counts = r["data"]["concept_counts"]
        assert counts.get("Gene", 0) >= 1


class TestCorpusIngestOffline:
    def test_corpus_ingest_and_retrieve(self):
        from langgraph_app.tools._bench_vendor import CORPUS

        text = "Boltz-2 predicts protein-ligand binding affinity approaching FEP accuracy."
        CORPUS.mkdir(parents=True, exist_ok=True)
        (CORPUS / "boltz_note.txt").unlink(missing_ok=True)
        try:
            ingest_res = assert_schema(
                rag._corpus_ingest(text=text, filename="boltz_note.txt"),
                "success",
                "corpus_ingest",
            )
            assert ingest_res["data"]["stored_as"] == "boltz_note.txt"
            r = rag._hybrid_retrieval(question="Boltz-2 binding affinity FEP accuracy")
            assert r["status"] == "success"
            docs = {c["document"] for c in r["data"]["chunks"]}
            assert "boltz_note.txt" in docs, f"ingested doc not retrieved: {docs}"
        finally:
            (CORPUS / "boltz_note.txt").unlink(missing_ok=True)

    def test_broken_json_skipped_without_junk(self):
        from langgraph_app.tools._bench_vendor import CORPUS

        name = "broken_ingest_test.json"
        (CORPUS / name).unlink(missing_ok=True)
        try:
            r = assert_schema(
                rag._corpus_ingest(text="{not valid json", filename=name),
                "error",
                "corpus_ingest",
            )
            assert "Skipped" in r["summary"]
            assert r["warnings"], "skipped document must be reported in warnings"
            assert not (CORPUS / name).exists(), "failed parse must not leave junk in corpus"
        finally:
            (CORPUS / name).unlink(missing_ok=True)


class TestPicoExtraction:
    EXAMPLE = (
        "In adults with type 2 diabetes and CKD, does semaglutide compared to placebo "
        "reduce major kidney disease events over 3 years?"
    )

    def test_documented_example(self):
        r = assert_schema(med._pico_extraction(question=self.EXAMPLE), "success", "pico_extraction")
        assert r["data"] == {
            "population": "adults with type 2 diabetes and CKD",
            "intervention": "semaglutide",
            "comparison": "placebo",
            "outcome": "major kidney disease events over 3 years",
        }

    def test_rct_style_sentences(self):
        expected = {
            "In adults with newly diagnosed type 2 diabetes, is once-weekly semaglutide "
            "more effective than sitagliptin for reducing HbA1c?": {
                "population": "adults with newly diagnosed type 2 diabetes",
                "intervention": "once-weekly semaglutide",
                "comparison": "sitagliptin",
                "outcome": "reducing HbA1c",
            },
            "Among hospitalized adults with COVID-19, does dexamethasone versus standard "
            "care reduce 28-day mortality?": {
                "population": "hospitalized adults with COVID-19",
                "intervention": "dexamethasone",
                "comparison": "standard care",
                "outcome": "28-day mortality",
            },
            "In patients with moderate-to-severe plaque psoriasis, does subcutaneous "
            "risankizumab compared with adalimumab improve skin clearance at week 16?": {
                "population": "patients with moderate-to-severe plaque psoriasis",
                "intervention": "subcutaneous risankizumab",
                "comparison": "adalimumab",
                "outcome": "skin clearance at week 16",
            },
            "Does aspirin therapy in pregnant women at high risk of preeclampsia reduce "
            "the incidence of preeclampsia compared with no treatment?": {
                "population": "pregnant women at high risk of preeclampsia",
                "intervention": "aspirin therapy",
                "comparison": "no treatment",
                "outcome": "preeclampsia",
            },
            "In children with acute otitis media, are immediate antibiotics versus "
            "watchful waiting superior for symptom resolution at 3 days?": {
                "population": "children with acute otitis media",
                "intervention": "immediate antibiotics",
                "comparison": "watchful waiting",
                "outcome": "symptom resolution at 3 days",
            },
        }
        for question, pico in expected.items():
            r = assert_schema(med._pico_extraction(question=question), "success", "pico_extraction")
            assert r["data"] == pico, f"PICO mismatch for: {question}\n got: {r['data']}"

    def test_non_pico_question_abstains(self):
        assert_schema(med._pico_extraction(question="tell me about dogs"), "abstain", "pico_extraction")
        assert_schema(med._pico_extraction(), "abstain", "pico_extraction")


class TestKnowledgeToolStatuses:
    def test_no_llm_configured_abstains(self, monkeypatch):
        from langgraph_app.tools import knowledge_tools as kt
        import langgraph_app.config as cfg

        monkeypatch.setattr(cfg, "DEEPSEEK_API_KEY", "")
        monkeypatch.setattr(cfg, "OPENAI_API_KEY", "")
        meta = kt.make_knowledge_tool("testdom", "testdom_knowledge_test", "Test", "Test Domain", "P")
        r = assert_schema(meta.func(question="what is X?"), "abstain", "testdom_knowledge_test")
        assert r["data"]["answer"] == ""
        assert any("DEEPSEEK_API_KEY" in w for w in r["warnings"])

    def test_llm_call_failure_returns_error(self, monkeypatch):
        from langgraph_app.tools import knowledge_tools as kt
        import langgraph_app.config as cfg
        import openai

        monkeypatch.setattr(cfg, "DEEPSEEK_API_KEY", "")
        monkeypatch.setattr(cfg, "OPENAI_API_KEY", "test-key")
        monkeypatch.setattr(cfg, "LLM_PROVIDER", "openai")

        class Boom:
            def __init__(self, **kwargs):
                raise RuntimeError("connection reset")

        monkeypatch.setattr(openai, "OpenAI", Boom)
        meta = kt.make_knowledge_tool("testdom2", "testdom2_knowledge_test", "Test", "Test Domain", "P")
        r = assert_schema(meta.func(question="what is X?"), "error", "testdom2_knowledge_test")
        assert r["data"]["answer"] == ""
        assert "LLM call error" in r["summary"]
        assert any("API key" in w and "LC4LSH_LLM_PROVIDER" in w for w in r["warnings"])
        # the envelope carries the registered tool name, not the domain default
        assert r["tool"] == "testdom2_knowledge_test"
