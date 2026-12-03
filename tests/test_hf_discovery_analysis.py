"""Live tests for HF tools, discovery tools, and structure/immuno analysis."""

import pytest

from conftest import assert_schema

import langgraph_app.tools.hf_tools as hf
import langgraph_app.tools.discovery_tools as dsc
import langgraph_app.tools.analysis_tools as ana


@pytest.mark.live
class TestHuggingFace:
    def test_model_search_esm(self):
        r = assert_schema(hf._hf_model_search(search="esm protein", limit=5), "success", "hf_model_search")
        assert r["data"]["models"] and all(m["id"] for m in r["data"]["models"])

    def test_dataset_preview_pubmedqa(self):
        r = assert_schema(
            hf._hf_dataset_preview(dataset="qiaojin/PubMedQA", config="pqa_artificial", n_rows=2),
            "success",
            "hf_dataset_preview",
        )
        assert "question" in r["data"]["columns"]
        assert r["data"]["num_examples_in_split"] > 100000

    def test_inference_without_token_abstains(self):
        from langgraph_app.config import get_secret

        if get_secret("HF_TOKEN"):
            pytest.skip("HF_TOKEN is set; abstain path not applicable")
        r = assert_schema(hf._hf_inference_run(prompt="hello"), "abstain", "hf_inference_run")
        assert "HF_TOKEN" in r["summary"]

    def test_space_call_hello_world(self):
        r = assert_schema(
            hf._hf_space_call(space_id="gradio/hello_world", payload='{"name": "LSB"}'),
            "success",
            "hf_space_call",
        )
        assert "LSB" in r["data"]["output"]


@pytest.mark.live
class TestDiscoveryTools:
    def test_hs_browse_keyword_routing(self):
        r = assert_schema(dsc._hs_browse(query="antibody single-cell dataset", limit=5), "success", "hs_browse")
        assert r["data"]["entries"]

    def test_hs_browse_lists_topics(self):
        r = assert_schema(dsc._hs_browse(), "success", "hs_browse")
        assert "biology" in r["data"]["topics"]

    @pytest.mark.slow
    def test_ensembl_xref_tp53(self):
        r = assert_schema(dsc._ensembl_xref(symbol="TP53"), "success", "ensembl_xref")
        assert r["data"]["ensembl_gene_id"] == "ENSG00000141510"

    def test_mygene_batch(self):
        r = assert_schema(dsc._mygene_lookup(genes="TP53, BRCA1, EGFR"), "success", "mygene_lookup")
        assert len(r["data"]["resolved"]) == 3
        assert r["data"]["not_found"] == []
        ids = [g["entrez_id"] for g in r["data"]["resolved"]]
        assert "7157" in ids  # TP53

    def test_string_tp53_partners(self):
        r = assert_schema(dsc._string_interactions(protein="TP53", limit=10), "success", "string_interactions")
        partners = [p["partner"] for p in r["data"]["partners"]]
        assert "MDM2" in partners or "ATM" in partners

    def test_jaspar_foxa1(self):
        r = assert_schema(dsc._jaspar_motif(tf_name="FOXA1"), "success", "jaspar_motif")
        assert any(p["matrix_id"].startswith("MA0148") for p in r["data"]["profiles"])

    def test_reactome_tp53_panel(self):
        r = assert_schema(
            dsc._reactome_pathways(genes="TP53, CDKN1A, MDM2, BAX, ATM, BRCA1"),
            "success",
            "reactome_pathways",
        )
        names = [p["name"] for p in r["data"]["pathways_top10"]]
        assert any("p53" in n.lower() or "DNA Damage" in n for n in names)


@pytest.mark.live
class TestStructureAndImmuno:
    def test_structure_predict_short_protein(self):
        seq = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGE"
        r = assert_schema(ana._structure_predict(sequence=seq), "success", "structure_predict")
        assert r["data"]["n_atom_records"] > 100
        if r["data"]["mean_plddt"] is not None:
            assert 0 < r["data"]["mean_plddt"] <= 100

    @pytest.mark.slow
    def test_mhc_binding_hla_a2(self):
        r = assert_schema(
            ana._mhc_binding(sequence="MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQ"),
            "success",
            "mhc_binding",
        )
        preds = r["data"]["predictions_top10"]
        assert preds and all(len(p["peptide"]) == 9 for p in preds)

    @pytest.mark.slow
    def test_enrich_gsea_p53_panel(self):
        genes = "TP53,BRCA1,ATM,CHEK2,CDKN1A,MDM2,BAX"
        r = assert_schema(ana._enrich_gsea(genes=genes), "success", "enrich_gsea")
        terms = r["data"]["significant_terms"]
        assert terms and ("p53" in terms[0]["term"].lower() or terms[0]["p_adj"] < 0.05)


class TestStructurePredictOffline:
    SEQ = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEY"
    PDB_LINE = "ATOM      1  CA  ALA A   1      11.104   6.134  -6.604  1.00 95.32           C\n"

    def test_pdb_text_returned_in_data(self, monkeypatch):
        import requests

        pdb = "HEADER    FAKE\n" + self.PDB_LINE * 50

        class Resp:
            text = pdb

            def raise_for_status(self):
                pass

        monkeypatch.setattr(requests, "post", lambda *a, **k: Resp())
        r = assert_schema(ana._structure_predict(sequence=self.SEQ), "success", "structure_predict")
        assert r["data"]["pdb_text"] == pdb

    def test_huge_pdb_truncated_with_warning(self, monkeypatch):
        import requests

        class Resp:
            text = "ATOM x\n" * 700_000  # ~5.6 MB

            def raise_for_status(self):
                pass

        monkeypatch.setattr(requests, "post", lambda *a, **k: Resp())
        r = assert_schema(ana._structure_predict(sequence=self.SEQ), "success", "structure_predict")
        assert len(r["data"]["pdb_text"]) == 2_000_000
        assert any("truncat" in w.lower() for w in r["warnings"])
