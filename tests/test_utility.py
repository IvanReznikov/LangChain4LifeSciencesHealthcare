"""Unit tests for utility tools (conversions, calculators, sandbox) - offline."""

import pytest

from conftest import assert_schema

import langgraph_app.tools.utility_tools as utl


class TestFastaConvert:
    def test_revcomp_known(self):
        r = assert_schema(
            utl._fasta_convert(fasta_text=">t\nATGGCCTTA", operation="revcomp"),
            "success",
            "fasta_convert",
        )
        assert r["data"]["records"][0]["result"] == "TAAGGCCAT"

    def test_translation_from_start(self):
        r = assert_schema(
            utl._fasta_convert(fasta_text=">t\nGGGATGGCCTTAGCCTAG", operation="translate"),
            "success",
            "fasta_convert",
        )
        # starts at first ATG: ATG GCC TTA GCC -> MALA
        assert r["data"]["records"][0]["result"] == "MALA"

    def test_dna_to_rna(self):
        r = assert_schema(utl._fasta_convert(fasta_text="ATCG", operation="dna2rna"), "success", "fasta_convert")
        assert r["data"]["records"][0]["result"] == "AUCG"

    def test_detect_protein_vs_dna(self):
        r = assert_schema(
            utl._fasta_convert(fasta_text="MTEYKLVVVGA", operation="detect"), "success", "fasta_convert"
        )
        assert r["data"]["records"][0]["result"] == "protein"
        r2 = assert_schema(utl._fasta_convert(fasta_text="ACGTACGTAC", operation="detect"), "success", "fasta_convert")
        assert r2["data"]["records"][0]["result"] == "dna"

    def test_multifasta_preserved(self):
        fa = ">a\nATGG\n>b\nTTAA"
        r = assert_schema(utl._fasta_convert(fasta_text=fa, operation="revcomp"), "success", "fasta_convert")
        ids = [rec["record"] for rec in r["data"]["records"]]
        assert ids == ["a", "b"]


class TestVcfToTable:
    VCF = (
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
        "7\t140453136\t.\tA\tT\t500\tPASS\tCSQ=missense&BR;AC=3\tGT:AD\t0/1:20,15\n"
    )

    def test_json_output(self):
        r = assert_schema(utl._vcf_to_table(vcf_text=self.VCF, output_format="json"), "success", "vcf_to_table")
        assert r["data"]["n_variants"] == 1
        assert "CSQ_CONSEQUENCE" not in r["data"]["payload_preview"]  # payload is flat JSON
        assert r["data"]["chromosomes"] == ["7"]

    def test_empty_abstains(self):
        assert_schema(utl._vcf_to_table(vcf_text="# nothing\n"), {"abstain", "none"}, "vcf_to_table")


class TestTableConvert:
    def test_csv_to_json_roundtrip(self):
        r = assert_schema(
            utl._table_convert(table_text="a,b\n1,x\n2,y", source_format="csv", target_format="json"),
            "success",
            "table_convert",
        )
        payload = r["data"]["payload"]
        assert '"b": "x"' in payload or '"b": "x"' in payload or '"b":"x"' in payload

    def test_bad_json_source_errors(self):
        assert_schema(
            utl._table_convert(table_text="{broken", source_format="json", target_format="csv"),
            "error",
            "table_convert",
        )


class TestBufferCalc:
    def test_mass_to_molarity_exact(self):
        r = assert_schema(
            utl._buffer_calc(operation="mass_to_molarity", substance="NaCl", mass_g=58.44, volume_ml=1000),
            "success",
            "buffer_calc",
        )
        assert abs(r["data"]["molarity_M"] - 1.0) < 0.001

    def test_molarity_to_mass(self):
        r = assert_schema(
            utl._buffer_calc(operation="mass_to_molarity", substance="NaCl", molarity_m=2.0, volume_ml=500),
            "success",
            "buffer_calc",
        )
        assert abs(r["data"]["grams"] - 58.44 * 2.0 * 0.5) < 0.01

    def test_dilution_c1v1c2v2(self):
        r = assert_schema(utl._buffer_calc(operation="dilution", c1=10, v1=5, c2=0.5), "success", "buffer_calc")
        d = r["data"]
        assert d["final_volume_ml"] == 100.0
        assert abs(d["add_diluent_ml"] - 95.0) < 1e-9


class TestCodeInterpreter:
    def test_simple_math(self):
        r = assert_schema(utl._code_interpreter(code="print(21*2)"), "success", "code_interpreter")
        assert r["data"]["exit_code"] == 0
        assert "42" in r["data"]["stdout"]

    def test_pandas_available(self):
        code = "import pandas as pd\ndf=pd.DataFrame({'x':[1,2,3]})\nprint(df.x.sum())"
        r = assert_schema(utl._code_interpreter(code=code), "success", "code_interpreter")
        assert r["data"]["stdout"].strip() == "6"

    @pytest.mark.parametrize("snippet", ["import os", "from subprocess import run", "__import__('os')"])
    def test_blocked_patterns(self, snippet):
        r = assert_schema(utl._code_interpreter(code=f"print('hi')\n{snippet}"), "blocked", "code_interpreter")

    def test_runtime_error_reported(self):
        r = assert_schema(utl._code_interpreter(code="1/0"), "error", "code_interpreter")
        assert r["data"]["exit_code"] != 0


class TestSandboxAudit:
    @pytest.mark.parametrize(
        "snippet, reason",
        [
            ("import os.path", "os.path"),
            ("from . import helper", "not allowed"),
            ("import importlib", "not allowed"),
            ("import numpy as np\nnp.savetxt('x.txt', [1])", "'savetxt'"),
            ("import pandas as pd\npd.read_csv('secret.csv')", "'read_csv'"),
            ("import math\nprint(getattr(math, 'sqrt')(4))", "'getattr'"),
            ("import math\nprint(math.__loader__)", "'__loader__'"),
            ("import numpy as np\nnp.random.__class__", "'__class__'"),
            ("x = '__class__'", "'__class__'"),
            # allowed: vetted libraries, plain attribute access and the safe __name__
            ("import numpy as np\nprint(np.__version__)", None),
            ("print(f'__name__: {__name__}')", None),
            ("def f(x):\n    return x  # import os", None),
        ],
    )
    def test_audit_snippet(self, snippet, reason):
        got = utl.audit_snippet(snippet)
        if reason is None:
            assert got is None, got
        else:
            assert got is not None and reason in got, got

    def test_syntax_error_is_left_to_the_child(self):
        assert utl.audit_snippet("def broken(:") is None
        assert_schema(utl._code_interpreter(code="def broken(:"), "error", "code_interpreter")


class TestGeneticCode:
    def test_codon_table_matches_the_ncbi_standard_code(self):
        table = pytest.importorskip("Bio.Data.CodonTable").unambiguous_dna_by_id[1]
        expected = dict(table.forward_table)
        expected.update({codon: "*" for codon in table.stop_codons})
        assert utl._CODON2AA == expected
