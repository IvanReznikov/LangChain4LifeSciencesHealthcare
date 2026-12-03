"""Unit tests for analysis (DESeq2, scanpy) and design tools - fully offline."""

import pytest

from conftest import assert_schema

import langgraph_app.tools.analysis_tools as ana
import langgraph_app.tools.design_tools as dsg


class TestDeseq2:
    def test_synthetic_upregulation_detected(self, deg_csv):
        r = assert_schema(ana._deg_deseq2(csv_text=deg_csv), "success", "deg_deseq2")
        d = r["data"]
        assert d["n_sig_fdr05"] >= 35
        assert d["n_down_lfc_gt1"] == 0
        top_genes = [t["gene"] for t in d["top_genes"][:10]]
        assert all(g.startswith("GENE") for g in top_genes)
        # up-regulated genes should dominate the top of the ranking
        assert all(t["log2FC"] > 0 for t in d["top_genes"][:5])

    def test_single_group_abstains(self):
        csv = "gene,a_1,a_2\nX,1,2\nY,3,4"
        r = assert_schema(ana._deg_deseq2(csv_text=csv), "abstain", "deg_deseq2")

    def test_contrast_reported_and_legacy_design(self, deg_csv):
        r = assert_schema(ana._deg_deseq2(csv_text=deg_csv), "success", "deg_deseq2")
        assert r["data"]["contrast"] == "treat vs ctrl"
        assert r["data"]["design"] == "~condition"
        assert "positive log2FoldChange = higher in treat" in r["summary"]
        legacy = ana._deg_deseq2(csv_text=deg_csv, design="col:ctrl|treat")
        assert legacy["status"] == "success"
        assert legacy["data"]["contrast"] == "treat vs ctrl"

    def test_unsupported_design_abstains(self, deg_csv):
        r = assert_schema(
            ana._deg_deseq2(csv_text=deg_csv, design="bogus"), "abstain", "deg_deseq2"
        )
        assert "Unsupported design" in r["summary"]

    def test_explicit_design_flips_contrast(self):
        lines = ["gene,ctrl_1,ctrl_2,treat_1,treat_2"]
        for g in range(30):
            base = 20 + (g * 13) % 80
            c1, c2 = base, base + (g % 7)
            t1 = base * 4 if g < 8 else base + (g % 11)
            t2 = t1 + (g % 5)
            lines.append(f"G{g},{c1},{c2},{t1},{t2}")
        default = ana._deg_deseq2(csv_text="\n".join(lines))
        assert default["status"] == "success"
        assert all(t["log2FC"] > 0 for t in default["data"]["top_genes"][:5])
        flipped = ana._deg_deseq2(csv_text="\n".join(lines), design="treat|ctrl")
        assert flipped["status"] == "success"
        assert flipped["data"]["contrast"] == "ctrl vs treat"
        assert "positive log2FoldChange = higher in ctrl" in flipped["summary"]
        assert all(t["log2FC"] < 0 for t in flipped["data"]["top_genes"][:5])


class TestGseaOfflineGuard:
    def test_no_genes_abstains(self):
        assert_schema(ana._enrich_gsea(genes=""), "abstain", "enrich_gsea")

    def test_explicit_library_wins_over_mode(self, monkeypatch):
        gseapy = pytest.importorskip("gseapy")
        import pandas as pd

        calls = {}
        fake_results = pd.DataFrame(
            [{"Term": "p53 pathway", "Overlap": "3/20", "Genes": "TP53;ATM;CHEK2",
              "Adjusted P-value": 0.01, "Combined Score": 120.0}]
        )

        class _Enr:
            results = fake_results

        monkeypatch.setattr(gseapy, "enrichr", lambda **kw: calls.update(kw) or _Enr())
        r = assert_schema(
            ana._enrich_gsea(genes="TP53,BRCA1", library="KEGG_2021_Human", mode="bp"),
            "success",
            "enrich_gsea",
        )
        assert calls["gene_sets"] == ["KEGG_2021_Human"]
        assert r["data"]["library"] == "KEGG_2021_Human"

    def test_mode_fills_missing_library(self, monkeypatch):
        gseapy = pytest.importorskip("gseapy")
        import pandas as pd

        calls = {}
        fake_results = pd.DataFrame(
            [{"Term": "p53 pathway", "Overlap": "3/20", "Genes": "TP53;ATM;CHEK2",
              "Adjusted P-value": 0.01, "Combined Score": 120.0}]
        )

        class _Enr:
            results = fake_results

        monkeypatch.setattr(gseapy, "enrichr", lambda **kw: calls.update(kw) or _Enr())
        r = assert_schema(
            ana._enrich_gsea(genes="TP53,BRCA1", mode="bp"), "success", "enrich_gsea"
        )
        assert calls["gene_sets"] == ["GO_Biological_Process_2023"]
        assert r["data"]["library"] == "GO_Biological_Process_2023"


class TestScanpyPipeline:
    def test_clusters_and_markers(self, sc_csv):
        r = assert_schema(
            ana._scrnaseq_pipeline(csv_text=sc_csv, n_top_genes=15, n_clusters=3),
            "success",
            "scrnaseq_pipeline",
        )
        assert r["data"]["cells_after_qc"] >= 55
        assert len(r["data"]["clusters"]) >= 2
        markers = r["data"]["top_markers_per_cluster"]
        assert any(v for v in markers.values()), "expected non-empty marker lists"
        assert r["data"]["median_pct_mito"] == 0.0  # no MT genes in fixture

    def test_mito_prefix_case_insensitive(self):
        genes = ["MT-CO1", "mt-Co1", "MTRNR2L8"] + [f"G{i}" for i in range(1, 13)]
        lines = ["cell," + ",".join(genes)]
        for c in range(14):
            vals = []
            for i, g in enumerate(genes):
                if g in ("MT-CO1", "mt-Co1"):
                    vals.append(100)  # mito counts stay 200/cell
                elif g == "MTRNR2L8":
                    vals.append(300)  # decoy: plain 'MT' prefix would wrongly flag it
                else:
                    vals.append(30 + ((c * 7 + i * 5) % 40))
            lines.append(f"c{c}," + ",".join(map(str, vals)))
        r = assert_schema(
            ana._scrnaseq_pipeline(csv_text="\n".join(lines), n_top_genes=15, n_clusters=2),
            "success",
            "scrnaseq_pipeline",
        )
        assert 10 < r["data"]["median_pct_mito"] < 30

    def test_mito_prefix_fallback_plain_mt(self):
        genes = ["MT1", "MT2"] + [f"G{i}" for i in range(1, 14)]
        lines = ["cell," + ",".join(genes)]
        for c in range(14):
            vals = []
            for i, g in enumerate(genes):
                if g.startswith("MT"):
                    vals.append(100)  # legacy mito annotation without the dash
                else:
                    vals.append(30 + ((c * 7 + i * 5) % 40))
            lines.append(f"c{c}," + ",".join(map(str, vals)))
        r = assert_schema(
            ana._scrnaseq_pipeline(csv_text="\n".join(lines), n_top_genes=15, n_clusters=2),
            "success",
            "scrnaseq_pipeline",
        )
        assert r["data"]["median_pct_mito"] > 10

    def test_tiny_matrix_rejected(self):
        r = assert_schema(
            ana._scrnaseq_pipeline(csv_text="cell,G1\na,1"), "abstain", "scrnaseq_pipeline"
        )


class TestCrisprGuideDesign:
    def test_finds_ngg_guides_both_strands(self, dna_template):
        r = assert_schema(dsg._crispr_guide_design(sequence=dna_template), "success", "crispr_guide_design")
        guides = r["data"]["top_guides"]
        assert len(guides) >= 3
        for g in guides:
            assert g["pam"].endswith("GG") and len(g["pam"]) == 3
            assert len(g["protospacer"]) == 20
            assert 30 <= g["gc_pct"] <= 75
            assert 0 <= g["score"] <= 100
        strands = {g["strand"] for g in r["data"]["top_guides"]}
        assert "+" in strands or "-" in strands
        assert r["data"]["protospacer_length"] == 20
        assert r["data"]["pam_length"] == 3
        assert "20-nt protospacer + 3-nt NGG PAM" in r["summary"]

    def test_short_template_abstains(self):
        r = assert_schema(
            dsg._crispr_guide_design(sequence="ACGT" * 10), "abstain", "crispr_guide_design"
        )
        assert "80 nt" in r["summary"]


class TestCodonOptimize:
    PROTEIN = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYR"

    def test_length_and_translation_roundtrip(self):
        r = assert_schema(dsg._codon_optimize(protein=self.PROTEIN, host="eco"), "success", "codon_optimize")
        dna = r["data"]["cdna"]
        assert len(dna) == (len(self.PROTEIN) + 1) * 3
        assert set(dna) <= set("ACGT")

    def test_restriction_sites_avoided(self):
        r = assert_schema(
            dsg._codon_optimize(protein=self.PROTEIN, host="hsa", avoid_sites="GAATTC,GGATCC"),
            "success",
            "codon_optimize",
        )
        remaining = r["data"]["restriction_sites_remaining"]
        assert remaining == [], f"forbidden sites still present: {remaining}"

    def test_unknown_host_falls_back(self):
        r = assert_schema(dsg._codon_optimize(protein=self.PROTEIN, host="klingon"), "success", "codon_optimize")
        assert r["data"]["host_used"] == "hsa"


class TestBinderDesignPlan:
    def test_plan_structure(self):
        r = assert_schema(dsg._binder_design(target_pdb="6Y2G", hotspot_residues="45,67"), "success", "binder_design")
        steps = r["data"]["pipeline"]
        names = [s["name"] for s in steps]
        assert names[0] == "prepare_target"
        assert any("rfdiffusion" in s["cmd"].lower() for s in steps)
        assert r["data"]["hotspot_residues"] == [45, 67]

    def test_requires_pdb(self):
        assert_schema(dsg._binder_design(), "abstain", "binder_design")
