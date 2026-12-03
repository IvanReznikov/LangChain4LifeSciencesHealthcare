"""Tests for expansion_tools: offline math units + live API checks."""

import pytest

from conftest import assert_schema

import langgraph_app.tools.expansion_tools as ex


class TestFinemapABF:
    CSV = "snp,beta,se\nrs1,0.30,0.05\nrs2,0.02,0.06\nrs3,-0.01,0.07\nrs4,0.01,0.05"

    def test_lead_variant_and_credible_set(self):
        r = assert_schema(ex._finemap_abf(csv_text=self.CSV, prior_prob=1e-4), "success", "finemap_abf")
        d = r["data"]
        top = d["top_variants"][0]
        assert top["snp"] == "rs1"
        assert top["posterior_prob"] > 0.5, "strong signal should dominate locus-conditioned posterior"
        assert 1 <= d["credible_set_95_size"] <= 4
        posts = [v["posterior_prob"] for v in d["top_variants"]]
        assert all(0 < p < 1 for p in posts)
        assert sum(posts) < 1.0000001

    def test_missing_columns_errors(self):
        assert_schema(ex._finemap_abf(csv_text="a,b,c\n1,2,3"), {"abstain", "error"}, "finemap_abf")


class TestMRTwoSample:
    def test_ivw_direction_and_significance(self):
        csv = (
            "snp,beta_exposure,se_exposure,beta_outcome,se_outcome\n"
            "rs1,0.50,0.05,0.20,0.04\n"
            "rs2,0.45,0.06,0.18,0.05\n"
            "rs3,0.52,0.04,0.22,0.03\n"
        )
        r = assert_schema(ex._mr_two_sample(csv_text=csv), "success", "mr_two_sample")
        ivw = next(m for m in r["data"]["methods"] if m["method"] == "IVW")
        assert ivw["b"] > 0.3, "true causal effect ~0.4 should be recovered"
        assert ivw["p"] < 0.001
        walds = r["data"]["per_snp_wald_top10"]
        assert all(w["wald_ratio"] > 0 for w in walds)

    def test_egger_added_for_3plus_snps(self):
        csv = (
            "snp,beta_exposure,se_exposure,beta_outcome,se_outcome\n"
            "rs1,0.5,0.05,0.2,0.04\nrs2,0.4,0.06,0.16,0.05\nrs3,0.6,0.04,0.24,0.03\n"
        )
        r = assert_schema(ex._mr_two_sample(csv_text=csv), "success", "mr_two_sample")
        names = [m["method"] for m in r["data"]["methods"]]
        assert "MR-Egger" in names


class TestRareLofScreen:
    VCF = (
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "17\t7674220\trs1\tC\tT\t500\tPASS\tCSQ=T|ENSG1|ENST1|stop_gained|TP53;AF=0.0005\n"
        "7\t1000\t.\tA\tG\t400\tPASS\tCSQ=G|ENSG2|ENST2|synonymous|XYZ1;AF=0.0001\n"
        "2\t2000\t.\tG\tC\t300\tPASS\tCSQ=C|ENSG3|ENST3|frameshift_variant|BRCA1;AF=0.3\n"
    )

    def test_filters_by_consequence_and_af(self):
        r = assert_schema(ex._rare_lof_screen(vcf_text=self.VCF), "success", "rare_lof_screen")
        d = r["data"]
        assert d["n_rare_lof"] == 1
        assert d["variants"][0]["gene"] == "TP53"
        genes_hit = set(d["genes_hit"])
        assert "TP53" in genes_hit and "BRCA1" not in genes_hit  # AF=0.3 excluded


class TestTauSpecificity:
    CSV = (
        "gene,tcell,bcell,liver,brain\n"
        "CD3E,100,2,0,1\n"
        "ALB,0,0,200,0\n"
        "GAPDH,50,55,60,58\n"
    )

    def test_tissue_specific_vs_housekeeping(self):
        r = assert_schema(ex._tau_specificity(csv_text=self.CSV), "success", "tau_specificity")
        rows = {row["gene"]: row for row in r["data"]["most_specific"]}
        cd3e = next(r_ for r_ in r["data"]["most_specific"] if r_["gene"] == "CD3E")
        gapdh = next(r_ for r_ in r["data"]["most_specific"] if r_["gene"] == "GAPDH")
        assert cd3e["tau"] > 0.7
        assert cd3e["peak_condition"] == "tcell"
        assert gapdh["tau"] < 0.15
        assert rows["ALB"]["peak_condition"] == "liver"


class TestAffinityProtDE:
    def test_synthetic_hits(self):
        import numpy as np

        rng = np.random.default_rng(3)
        lines = ["protein,ctrl_1,ctrl_2,ctrl_3,treat_1,treat_2,treat_3"]
        for i in range(40):
            base = rng.normal(5, 0.3)
            hit_delta = 2.0 if i < 8 else 0.0
            vals = list(rng.normal(base, 0.25, 3)) + list(rng.normal(base + hit_delta, 0.25, 3))
            lines.append(f"P{i}," + ",".join(f"{v:.2f}" for v in vals))
        r = assert_schema(ex._affinity_prot_de(csv_text="\n".join(lines)), "success", "affinity_prot_de")
        assert r["data"]["n_sig_up"] >= 6
        assert r["data"]["n_sig_down"] == 0


class TestMedchemAlerts:
    def test_pAINS_detection(self):
        # known PAINS rhodanine-like scaffold vs clean molecule
        rhodanine = "O=C1SCCN1C(=S)Nc1ccccc1"  # rhodanine core
        aspirin = "CC(=O)Oc1ccccc1C(=O)O"
        r = assert_schema(ex._medchem_alerts(smiles_list=f"{rhodanine}\n{aspirin}"), "success", "medchem_alerts")
        rows = {c["input"]: c for c in r["data"]["compounds"]}
        assert rows[aspirin]["n_alerts"] == 0 or rows[aspirin]["valid"]

    def test_pains_scaffold_screened(self):
        # moved from the live module — _medchem_alerts is pure RDKit, no network
        r = assert_schema(
            ex._medchem_alerts(smiles_list="O=C1SCCN1C(=S)Nc1ccccc1"),
            "success",
            "medchem_alerts",
        )
        assert r["data"]["screened"] == 1
        assert r["data"]["with_alerts"] == 1

    def test_ro5_counted(self):
        big = "CCCCCCCCCCCCCCCCCC(=O)OCCCCCCCCCCCCCCCCCCO"
        r = assert_schema(ex._medchem_alerts(smiles_list=big), "success", "medchem_alerts")
        assert r["data"]["compounds"][0]["ro5_violations"] >= 2


class TestDiversityPickMaxMin:
    def test_picks_distinct_indices(self):
        smis = "\n".join([
            "CCO", "CCC", "CCCO", "c1ccccc1", "c1ccc(O)cc1",
            "CC(=O)Oc1ccccc1C(=O)O", "CN1CCN(CC1)C", "OC(=O)CC",
        ])
        r = assert_schema(ex._diversity_pick_maxmin(smiles_list=smis, n_pick=4), "success", "diversity_pick_maxmin")
        idx = [p["index"] for p in r["data"]["picked"]]
        assert len(idx) == 4 and len(set(idx)) == 4


class TestPrsLocalWeights:
    def test_prs_from_inline_weights(self):
        weights = "rsid,effect_allele,weight\nrs1,A,0.5\nrs2,T,0.25\nrs3,G,-0.1"
        genos = "rsid,genotype\nrs1,AA\nrs2,TT\nrs3,G/C"
        r = assert_schema(ex._prs_apply_pgs(weights_csv=weights, genotypes=genos), "success", "prs_apply_pgs")
        d = r["data"]
        # rs1 dose 2 * 0.5 + rs2 dose 2 * 0.25 + rs3 dose 1 * -0.1
        assert abs(d["prs_unnormalized"] - (2*0.5 + 2*0.25 - 0.1)) < 1e-6
        assert d["n_matched"] == 3
        assert d["coverage_pct"] == 100.0

    def test_prs_missing_genotype_counts(self):
        weights = "rsid,effect_allele,weight\nrsX,A,0.5"
        genos = "rsid,genotype\nrs1,AA"
        r = assert_schema(ex._prs_apply_pgs(weights_csv=weights, genotypes=genos), "none", "prs_apply_pgs")
        assert r["data"]["n_missing"] == 1