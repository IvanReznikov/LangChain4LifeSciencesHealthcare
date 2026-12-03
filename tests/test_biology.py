"""Unit + live tests for biology_tools."""

import pytest

from conftest import assert_schema

import langgraph_app.tools.biology_tools as bio


class TestSeqStats:
    def test_gc_and_skew(self, dna_template):
        r = assert_schema(bio._seq_stats(sequence=dna_template), "success", "seq_stats")
        gc = r["data"]["gc_percent"]
        assert 0 < gc < 100
        assert -1 <= r["data"]["gc_skew"] <= 1
        assert r["data"]["length"] >= 200

    def test_pure_at(self):
        r = assert_schema(bio._seq_stats(sequence="ATATATATAT" * 10), "success", "seq_stats")
        assert r["data"]["gc_percent"] == 0.0
        assert r["data"]["gc_skew"] is None

    def test_too_short_abstains(self):
        assert_schema(bio._seq_stats(sequence="ACGTACGT"), "abstain", "seq_stats")


class TestProtProps:
    def test_known_values(self, protein_seq):
        r = assert_schema(bio._prot_props(sequence=protein_seq), "success", "prot_props")
        d = r["data"]
        assert d["length"] == len(protein_seq)
        # HRAS fragment: MW ~5.5 kDa, acidic-ish pI
        assert 5000 < d["molecular_weight_da"] < 6000
        assert 0 <= d["isoelectric_point"] <= 14
        assert -4.5 <= d["gravy_hydropathy"] <= 4.5

    def test_invalid_residues_flagged(self):
        r = assert_schema(bio._prot_props(sequence="MXZT" * 10), "success", "prot_props")
        assert any("Invalid" in w for w in r["warnings"])
        assert r["data"]["length"] == 20  # only M/T survive cleaning


class TestFastqQC:
    FASTQ = "\n".join(f"@r{i}\nACGTACGTAC\n+\n{'I'*10}" for i in range(3))

    def test_counts_and_quality(self):
        r = assert_schema(bio._fastq_qc(fastq_text=self.FASTQ), "success", "fastq_qc")
        assert r["data"]["reads_scanned"] == 3
        assert r["data"]["mean_quality_phred"] == 40.0

    def test_garbage_input_abstains(self):
        assert_schema(bio._fastq_qc(fastq_text="not a fastq"), "abstain", "fastq_qc")


class TestCountMatrixQC:
    CSV = "gene,s1,s2,s3\nA,10,12,11\nB,0,1,2\nC,100,90,95"

    def test_flags(self):
        r = assert_schema(bio._count_matrix_qc(csv_text=self.CSV), "success", "count_matrix_qc")
        assert r["data"]["genes_rows"] == 3
        assert not r["data"]["negative_values"]

    def test_normalized_matrix_flagged(self):
        csv_neg = "gene,a,b\nA,-1.5,2.0\nB,3.3,0.1"
        r = assert_schema(bio._count_matrix_qc(csv_text=csv_neg), "success", "count_matrix_qc")
        assert r["data"]["negative_values"]
        assert any("normalized" in w.lower() for w in r["warnings"])


class TestPrimerDesign:
    def test_heuristic_pair_within_bounds(self, dna_template):
        r = assert_schema(
            bio._primer_design(sequence=dna_template, amplicon_min=80, amplicon_max=400),
            "success",
            "primer_design",
        )
        pair = r["data"]["pairs"][0]
        assert 80 <= pair["product_size"] <= 400
        for primer in (pair["forward"], pair["reverse"]):
            assert set(primer) <= set("ACGT")

    def test_short_template_none(self):
        assert_schema(bio._primer_design(sequence="ACGT" * 5), {"abstain", "none"}, "primer_design")

    def test_primers_bind_the_template_at_the_reported_product(self, dna_template):
        pair = bio._primer_design(sequence=dna_template)["data"]["pairs"][0]
        fwd_start = dna_template.index(pair["forward"])
        rev_site = pair["reverse"].translate(str.maketrans("ACGT", "TGCA"))[::-1]
        rev_end = dna_template.index(rev_site) + len(rev_site)
        assert rev_end - fwd_start == pair["product_size"]
        assert 40 <= 100 * (pair["forward"].count("G") + pair["forward"].count("C")) / len(pair["forward"]) <= 60

    def test_template_shorter_than_the_amplicon_window(self, dna_template):
        r = assert_schema(
            bio._primer_design(sequence=dna_template[:60], amplicon_min=100, amplicon_max=300),
            "success",
            "primer_design",
        )
        pair = r["data"]["pairs"][0]
        assert 44 <= pair["product_size"] <= 60  # never claims a product longer than the template
        assert any("shorter than the 100-300 bp amplicon" in w for w in r["warnings"])
        assert any("primer3" in w for w in r["warnings"])  # names the engine that actually ran

    def test_template_under_44nt_abstains(self):
        r = assert_schema(bio._primer_design(sequence="ACGT" * 10), "abstain", "primer_design")
        assert "44" in r["summary"] and not r["data"]


class TestProteinSequenceQC:
    def test_composition_and_ratios(self, protein_seq):
        r = assert_schema(bio._protein_sequence_qc(sequence=protein_seq), "success", "protein_sequence_qc")
        d = r["data"]
        assert d["length"] == len(protein_seq) and d["is_valid"] and not d["invalid_residues"]
        assert sum(d["composition"].values()) == len(protein_seq)
        assert abs(d["charged_ratio"] - round(sum(protein_seq.count(a) for a in "DEKRH") / len(protein_seq), 3)) < 1e-9

    def test_invalid_residue_is_reported(self):
        r = assert_schema(
            bio._protein_sequence_qc(sequence="MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETX"),
            "success",
            "protein_sequence_qc",
        )
        assert r["data"]["invalid_residues"] == ["X"] and not r["data"]["is_valid"]
        assert any("Invalid residues found: X" in w for w in r["warnings"])

    def test_dna_is_not_mistaken_for_a_peptide(self):
        # A, C, G and T are also one-letter amino-acid codes
        r = assert_schema(bio._protein_sequence_qc(sequence="ACGT" * 6), "abstain", "protein_sequence_qc")
        assert "DNA/RNA" in r["summary"]

    def test_no_input_abstains(self):
        assert_schema(bio._protein_sequence_qc(), "abstain", "protein_sequence_qc")


class TestOmicsQC:
    def test_missing_values_and_numeric_summary(self):
        r = assert_schema(
            bio._omics_qc(csv_text="gene,log2fc,padj\nG1,1.5,0.01\nG2,-0.5,\nG3,2.0,0.2"),
            "success",
            "omics_qc",
        )
        d = r["data"]
        assert (d["rows"], d["columns"]) == (3, 3) and d["numeric_columns"] == ["log2fc", "padj"]
        assert d["missing_values"]["padj"] == 1 and d["missing_pct"]["padj"] == 33.33
        assert d["numeric_summary"]["log2fc"] == {"mean": 1.0, "std": 1.323}

    def test_no_data_abstains(self):
        assert_schema(bio._omics_qc(), "abstain", "omics_qc")
        assert_schema(bio._omics_qc(csv_text=",,,"), "abstain", "omics_qc")  # parses, but nothing to QC


class TestVariantAnnotate:
    @pytest.mark.live
    def test_tp53_missense(self):
        r = assert_schema(
            bio._variant_annotate(hgvs="NM_000546.6:c.743G>A"),
            "success",
            "variant_annotate",
        )
        genes = [a["gene_symbol"] for a in r["data"]["annotations"]]
        assert "TP53" in genes
        assert r["data"]["most_severe_consequence"] == "missense_variant"

    def test_no_input_abstains(self):
        assert_schema(bio._variant_annotate(), "abstain", "variant_annotate")


class TestStructFetch:
    @pytest.mark.live
    def test_uniprot_alphafold(self):
        r = assert_schema(bio._struct_fetch(identifier="P04637"), "success", "struct_fetch")
        assert r["data"]["source"] == "AlphaFold DB"
        assert r["data"]["model_available"]

    @pytest.mark.live
    def test_pdb_entry(self):
        r = assert_schema(bio._struct_fetch(identifier="1CRN"), "success", "struct_fetch")
        assert r["data"]["pdb_id"] == "1CRN"
        assert r["data"]["download_url"].endswith(".pdb")


@pytest.mark.slow
class TestNCBILive:
    @pytest.mark.live
    def test_seq_fetch_accession(self):
        r = assert_schema(bio._seq_fetch_ncbi(query="NM_000546", retmax=1), "success", "seq_fetch_ncbi")
        rec = r["data"]["records"][0]
        assert rec["length"] > 100
        assert rec["organism"] == "Homo sapiens"

    @pytest.mark.live
    def test_blast_protein_hits_swissprot(self):
        hras = (
            "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQY"
            "MRTGEGFLCVFAINNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDLAARTVESRQAQDLARSYGIPYI"
            "ETSAKTRQGVEDAFYTLVREIRQHKLRKLNPPDESGPGCMSCKCVLS"
        )
        # Phase 1: submit (may return an RID if NCBI queue is busy)
        r1 = assert_schema(
            bio._blast_search(sequence=hras, hitlist_size=5, wait_s=90),
            {"success", "abstain"},
            "blast_search",
        )
        if r1["status"] == "success":
            hits = r1["data"]["hits"]
        else:
            rid = r1["data"]["rid"]
            assert rid, "expected an RID for resubmission"
            # Phase 2: poll with the RID (NCBI queues can be minutes long)
            r2 = assert_schema(
                bio._blast_search(rid=rid, wait_s=420),
                {"success", "abstain"},
                "blast_search",
            )
            if r2["status"] != "success":
                pytest.skip(f"NCBI queue still busy after ~8 min (RID={rid})")
            hits = r2["data"]["hits"]
        assert hits and hits[0]["percent_identity"] > 90
