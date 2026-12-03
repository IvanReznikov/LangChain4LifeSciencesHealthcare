"""Regression tests for the defects found by the final pre-PR review.

Each test pins one reviewed fix: a wrong number, a dishonest status, an unescaped
value or a request that should have been blocked.
"""
import importlib
import json

import pytest

from conftest import assert_schema

bio = importlib.import_module("langgraph_app.tools.biology_tools")
dd = importlib.import_module("langgraph_app.tools.drug_discovery_tools")
des = importlib.import_module("langgraph_app.tools.design_tools")
an = importlib.import_module("langgraph_app.tools.analysis_tools")
utl = importlib.import_module("langgraph_app.tools.utility_tools")
ex = importlib.import_module("langgraph_app.tools.expansion_tools")
med = importlib.import_module("langgraph_app.tools.medical_tools")
calc = importlib.import_module("langgraph_app.tools.clinical_calculators")
kt = importlib.import_module("langgraph_app.tools.knowledge_tools")
reg = importlib.import_module("langgraph_app.tools.registry")

# ── scientific correctness ─────────────────────────────────────
PROTEINS = {
    "lysozyme": "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGDGMNAWVAWRNRCKGTDVQAWIRGCRL",
    "rnase_a": "KETAAAKFERQHMDSSTSAASSSNYCNQMMKSRNLTKDRCKPVNTFVHESLADVQAVCSQKNVACKNGQTNCYQSYSTMSITDCRETGSSKYPNCAYKTTQANKHIIVACEGNPYVPVHFDASV",
    "insulin_b": "FVNQHLCGSHLVEALYLVCGERGFFYTPKT",
}


def test_isoelectric_point_matches_biopython():
    """The pI must follow a physically consistent pKa set: the C-terminus is a carboxyl (pKa ~3.6)."""
    ProtParam = pytest.importorskip("Bio.SeqUtils.ProtParam")
    for name, seq in PROTEINS.items():
        ours = bio._prot_props(sequence=seq)["data"]["isoelectric_point"]
        assert abs(ours - ProtParam.ProteinAnalysis(seq).isoelectric_point()) <= 0.02, name
    assert bio._prot_props(sequence=PROTEINS["lysozyme"])["data"]["isoelectric_point"] > 9  # basic protein


def test_esol_uses_the_aromatic_atom_proportion():
    """Delaney's AP is aromatic atoms / heavy atoms (benzene 1.0, toluene 6/7), not ring count."""
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, Lipinski

    for smiles in ("c1ccccc1", "Cc1ccccc1", "c1ccc2ccccc2c1"):
        mol = Chem.MolFromSmiles(smiles)
        ap = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / mol.GetNumHeavyAtoms()
        expected = (
            0.16 - 0.63 * Crippen.MolLogP(mol) - 0.0062 * Descriptors.MolWt(mol)
            + 0.066 * Lipinski.NumRotatableBonds(mol) - 0.74 * ap
        )
        assert dd._esol_logs(mol) == round(expected, 3), smiles
    # the old ring-count term (1/6 for benzene) made benzene look 0.6 log units more soluble
    assert dd._esol_logs(Chem.MolFromSmiles("c1ccccc1")) < -2.0


def test_child_pugh_bands_include_their_upper_bound():
    """Bilirubin 3.0 mg/dL lies inside the published 2-3 band (2 points), not above it."""
    def bili_points(value):
        r = assert_schema(
            calc._liver_scores(bilirubin_mg_dl=value, inr=1.0, creatinine_mg_dl=1.0, sodium_mmol_l=138,
                               albumin_g_dl=4.5),
            "success", "liver_scores",
        )
        return r["data"]["child_pugh_components"]["bilirubin"]

    assert bili_points(1.99) == 1 and bili_points(2.0) == 2  # the band is inclusive at both ends
    assert bili_points(3.0) == 2 and bili_points(3.01) == 3

    inr = assert_schema(
        calc._liver_scores(bilirubin_mg_dl=1.0, inr=2.3, creatinine_mg_dl=1.0, sodium_mmol_l=138, albumin_g_dl=4.5),
        "success", "liver_scores",
    )["data"]["child_pugh_components"]["INR"]
    assert inr == 2  # INR 1.7-2.3 is the 2-point band


def test_sarle_bimodality_coefficient():
    """Uniform data is bimodality-neutral (BC = 5/9); a two-point mixture is flagged."""
    import numpy as np

    n = 200
    flat = (np.arange(n) + 0.5) / n  # exact uniform quantiles: zero skew, excess kurtosis -1.2
    mix = np.concatenate([np.full(n // 2, -2.0) + 0.01, np.full(n // 2, 2.0) - 0.01])
    csv = "gene," + ",".join(f"c{i}" for i in range(n)) + "\n" + "\n".join(
        "g%d," % i + ",".join(f"{v:.4f}" for v in row) for i, row in enumerate([flat, mix])
    )
    r = assert_schema(ex._tau_specificity(csv_text=csv), "success", "tau_specificity")
    bim = {row["gene"]: row["bimodality"] for row in r["data"]["most_specific"]}
    assert abs(bim["g0"] - 5 / 9) < 0.02, bim  # (0^2 + 1) / (-1.2 + 3)
    assert bim["g1"] > 0.555, bim


def test_mr_reports_heterogeneity_and_random_effects():
    """Discordant instruments widen the random-effects SE and trigger a warning."""
    csv = (
        "snp,beta_exposure,se_exposure,beta_outcome,se_outcome\n"
        "rs1,0.50,0.05,0.20,0.04\nrs2,0.45,0.06,0.18,0.05\n"
        "rs3,0.52,0.04,0.45,0.03\nrs4,0.48,0.05,-0.05,0.04\n"
    )
    r = assert_schema(ex._mr_two_sample(csv_text=csv), "success", "mr_two_sample")
    methods = {m["method"]: m for m in r["data"]["methods"]}
    assert {"IVW", "IVW random-effects", "MR-Egger"} <= set(methods)
    assert methods["IVW random-effects"]["I2"] > 0.5
    assert methods["IVW random-effects"]["se"] > methods["IVW"]["se"]
    assert any("heterogeneity" in w for w in r["warnings"])


def test_rare_lof_screen_names_the_gene_not_the_impact_term():
    vcf = (
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "17\t7674220\trs1\tC\tT\t500\tPASS\tCSQ=T|stop_gained|HIGH|TP53|ENSG00000141510|ENST00000269305;AF=0.0001\n"
        "7\t55259515\trs2\tTTCGG\tT\t500\tPASS\tANN=T|stop_gained|HIGH|CFTR|ENSG00000001626;AF=0.0002\n"
    )
    r = assert_schema(ex._rare_lof_screen(vcf_text=vcf), "success", "rare_lof_screen")
    assert r["data"]["genes_hit"] == ["CFTR", "TP53"]
    assert [h["gene"] for h in r["data"]["variants"]] == ["TP53", "CFTR"]


# ── honest statuses ────────────────────────────────────────────
def test_zero_record_fasta_is_not_a_success():
    r = assert_schema(bio._fasta_parser(fasta_text="just some plain text"), "none", "fasta_parser")
    assert "No FASTA records" in r["summary"]


def test_empty_vcf_reply_from_ensembl_vep_is_none(monkeypatch):
    import requests

    class Resp:
        status_code = 200

        def json(self):
            return []

    monkeypatch.setattr(requests, "get", lambda *a, **k: Resp())
    r = assert_schema(bio._variant_annotate(hgvs="AGT:c.803T>C"), "none", "variant_annotate")
    assert "no transcript consequence" in r["summary"]


def test_ncbi_error_text_is_never_parsed_as_a_record(monkeypatch):
    import langgraph_app.tools._http as http

    calls = []

    def fake_json(url, params=None, **kwargs):
        calls.append(url.rsplit("/", 1)[-1])
        if url.endswith("esearch.fcgi"):
            return {"esearchresult": {"idlist": ["999"]}}
        return {"result": {"uids": ["999"]}}

    monkeypatch.setattr(http, "get_json", fake_json)
    monkeypatch.setattr(http, "get_text", lambda url, params=None, **kwargs: "Error: UID 999 not found")

    r = assert_schema(bio._seq_fetch_ncbi(query="TP53"), "none", "seq_fetch_ncbi")
    assert "no records" in r["summary"] and "esearch.fcgi" in calls  # a gene symbol is searched, not fetched
    calls.clear()
    assert assert_schema(bio._seq_fetch_ncbi(query="NM_000546.2"), "none", "seq_fetch_ncbi")["status"] == "none"
    assert "esearch.fcgi" not in calls  # a real accession goes straight to efetch


def test_shifted_fastq_and_non_positive_kmer_are_refused():
    assert assert_schema(
        bio._fastq_qc(fastq_text="@r1\nACGT\n+\nIIII\nr2\nACGT\n+\nIIII"), "error", "fastq_qc"
    )["status"] == "error"
    good = assert_schema(bio._fastq_qc(fastq_text="@r1\nACGT\n+\nIIII\n@r2\nACGT\n+\nIIII\n"), "success", "fastq_qc")
    assert good["data"]["reads_scanned"] == 2
    assert assert_schema(bio._seq_stats(sequence="ACGT" * 20, k=0), "abstain", "seq_stats")["status"] == "abstain"


def test_all_invalid_smiles_is_an_error_for_every_admet_tool():
    bad = "not-a-smiles,also bad"
    for name, fn in (
        ("solubility_esol", dd._solubility_esol),
        ("druglikeness_panel", dd._druglikeness_panel),
        ("cns_mpo", dd._cns_mpo),
        ("boiled_egg_position", dd._boiled_egg_position),
    ):
        assert assert_schema(fn(smiles_list=bad), "error", name)["status"] == "error"


def test_cns_mpo_summary_names_the_best_compound():
    r = assert_schema(dd._cns_mpo(smiles_list="CCO\nc1ccccc1"), "success", "cns_mpo")
    assert "best" in r["summary"]


def test_go_enrich_result_carries_its_own_tool_name(monkeypatch):
    gp = pytest.importorskip("gseapy")

    def offline(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(gp, "enrichr", offline)
    r = assert_schema(an._go_enrich(genes="TP53,BRCA1"), "error", "go_enrich")
    assert r["tool"] == "go_enrich"


def test_knowledge_tools_report_their_registered_name():
    meta = kt.make_knowledge_tool("research", "research_planner_knowledge_test", "d", "Research", "p")
    assert meta.func(question="q")["tool"] == "research_planner_knowledge_test"
    assert meta.func.__name__ == "_research_planner_knowledge_test"


def test_finemap_records_sample_sizes_instead_of_ignoring_them():
    csv = "snp,beta,se\nrs1,0.2,0.05\nrs2,0.1,0.05\nrs3,-0.05,0.05\n"
    r = assert_schema(ex._finemap_abf(csv_text=csv, n_cases=2000, n_controls=3000), "success", "finemap_abf")
    assert r["data"]["n_cases"] == 2000 and r["data"]["n_controls"] == 3000
    assert any("not used" in w for w in r["warnings"])


def test_faers_zero_matches_is_none_not_error(monkeypatch):
    import requests

    import langgraph_app.tools.clinical_tools as ct

    def not_found(url, params=None, **kwargs):
        raise requests.HTTPError(response=type("Response", (), {"status_code": 404})())

    monkeypatch.setattr(ct, "get_json", not_found)
    r = assert_schema(ct._faers_signal(drug="nomatchdrug", reaction="headache"), "none", "faers_signal")
    assert "no report" in r["summary"]


def test_pubchem_never_receives_a_whole_question_as_a_name(monkeypatch):
    """A graph team passes the full prompt to every planned tool; only a real name may reach PubChem."""
    import langgraph_app.tools._http as http
    import langgraph_app.tools.chemistry_tools as chem

    urls = []

    def not_found(url, *args, **kwargs):
        urls.append(url)
        return {"NotFound": True}

    monkeypatch.setattr(http, "get_json", not_found)
    question = "Profile atorvastatin for oral drug-likeness and ADMET alerts: SMILES CC(=O)Oc1ccccc1C(=O)O"
    r = assert_schema(chem._pubchem_query(question=question), "abstain", "pubchem_query")
    assert "identifier" in r["summary"] and urls == []
    # an explicit identifier is still looked up
    assert_schema(chem._pubchem_query(identifier="aspirin"), "none", "pubchem_query")
    assert urls and "/compound/name/aspirin/" in urls[0]


def test_a_whole_question_becomes_a_focused_literature_query(monkeypatch):
    """Verbatim, a sentence makes Europe PMC AND every word and return loosely related papers."""
    import langgraph_app.tools._http as http
    import langgraph_app.tools.rag_tools as rag

    calls = []

    def fake(url, params=None, **kwargs):
        calls.append(params)
        if len(calls) == 1:
            return {"hitCount": 0, "resultList": {"result": []}}
        return {"hitCount": 3, "resultList": {"result": [
            {"title": "Adagrasib after sotorasib", "pubYear": "2024", "citedByCount": "9"},
        ]}}

    monkeypatch.setattr(http, "get_json", fake)
    question = "What response rates were reported for adagrasib and sotorasib in our KRAS G12C notes?"
    r = assert_schema(rag._lit_search(question=question), "success", "lit_search")
    first = calls[0]["query"]
    # content terms in order of appearance; the question words are gone
    assert first.startswith("(TITLE_ABS:response OR TITLE_ABS:responses) AND (TITLE_ABS:rate OR TITLE_ABS:rates)")
    assert "TITLE_ABS:adagrasib" in first and "TITLE_ABS:g12c" in first and "TITLE_ABS:kras" in first
    for noise in ("what", "were", "reported", "our", "notes"):
        assert noise not in first
    assert calls[0]["sort"] == "CITED desc"
    # nothing matched in a title or abstract: one retry over the full text
    assert "TITLE_ABS" not in calls[1]["query"]
    assert r["data"]["scope"] == "full text" and "in full text (most-cited first)" in r["summary"]
    # a keyword query is sent exactly as given, with the default ordering
    assert_schema(rag._lit_search(query="KRAS G12C inhibitor resistance"), "success", "lit_search")
    assert calls[2]["query"] == "KRAS G12C inhibitor resistance" and "sort" not in calls[2]
    # the registry aliases `query` to the question: a sentence arriving there is focused too
    # (an acronym such as ARDS is searched as written)
    assert_schema(rag._lit_search(query="What evidence supports dexamethasone in ARDS mortality?"), "success", "lit_search")
    assert calls[3]["query"] == (
        "(TITLE_ABS:dexamethasone OR TITLE_ABS:dexamethasones) AND TITLE_ABS:ards "
        "AND (TITLE_ABS:mortalities OR TITLE_ABS:mortality)"
    )


def test_boiled_egg_uses_the_published_ellipses():
    """The yolk lies inside the white, and well-absorbed drugs are not classed as poorly absorbed."""
    drugs = {
        "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
        "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "diazepam": "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",
        "imatinib": "Cc1ccc(nc1Nc2nccc(n2)-c3cccnc3)NC(=O)c4ccc(cc4)CN5CCN(C)CC5",
        "imipramine": "CN(C)CCCN1c2ccccc2CCc2ccc(Cl)cc21",
    }
    rows = {}
    for smi in drugs.values():
        r = assert_schema(dd._boiled_egg_position(smiles_list=smi), "success", "boiled_egg_position")
        rows[smi] = r["data"]["compounds"][0]
    assert all(row["in_white_egg"] and row["gi_absorption"] == "high" for row in rows.values()), rows
    for name in ("diazepam", "imipramine"):  # brain-penetrant: in the yolk, hence also in the white
        assert rows[drugs[name]]["in_yolk"] and rows[drugs[name]]["bbb_permeant"] == "yes", name
    for name in ("caffeine", "imatinib"):  # absorbed but not brain-penetrant by this model
        assert not rows[drugs[name]]["in_yolk"], name
    assert "pgp_substrate_likelihood" not in rows[drugs["aspirin"]]  # the yolk is not a P-gp call


def test_report_says_when_tools_ran_but_failed(monkeypatch, tmp_path):
    """With an empty corpus the retrieval tool abstains: the report must not claim nothing matched."""
    import langgraph_app.service as svc
    import langgraph_app.tools._bench_vendor as bv

    monkeypatch.setattr(bv, "CORPUS", tmp_path)
    monkeypatch.setattr(bv, "_chunk_cache", None)
    markdown, trace, _artifacts, _warnings = svc._run_direct("What does our local evidence corpus say about Boltz-2?")
    assert "Tools Ran Without a Successful Result" in markdown
    assert "hybrid_retrieval" in markdown and "No local deterministic tool directly matched" not in markdown


def test_prs_skips_indel_effect_alleles_and_says_so():
    csv = "rsid,effect_allele,weight\nrs1,A,0.1\nrs2,AT,0.5\n"
    r = assert_schema(
        ex._prs_apply_pgs(weights_csv=csv, genotypes="rsid,gt\nrs1,AA\nrs2,ATAT"), "success", "prs_apply_pgs"
    )
    assert r["data"]["n_matched"] == 1 and r["data"]["n_unsupported_indel"] == 1
    assert abs(r["data"]["prs_unnormalized"] - 0.2) < 1e-9
    assert any("indel" in w for w in r["warnings"])


# ── input handling ─────────────────────────────────────────────
def test_formula_mass_refuses_what_it_cannot_parse():
    assert abs(utl._formula_mw("NaCl") - 58.443) < 0.01
    assert abs(utl._formula_mw("C6H12O6") - 180.156) < 0.01
    for formula in ("MgSO4.7H2O", "Ca3(PO4)2", "NaCl·2H2O", "NaCl 2", "Xx9", ""):
        assert utl._formula_mw(formula) is None, formula


def test_buffer_calc_reads_units_and_rejects_impossible_dilutions():
    r = assert_schema(
        utl._buffer_calc(operation="mass_to_molarity", substance="NaCl", mw=58.44, question="0.5 g in 100 mL"),
        "success", "buffer_calc",
    )
    assert r["data"]["operation"] == "mass_to_molarity" and abs(r["data"]["molarity_M"] - 0.0856) < 0.001
    r = assert_schema(utl._buffer_calc(operation="dilution", question="10 M stock to 0.5 M, want 20 mL"), "success", "buffer_calc")
    assert abs(r["data"]["stock_volume_ml"] - 1.0) < 1e-9 and abs(r["data"]["add_diluent_ml"] - 19.0) < 1e-9
    r = assert_schema(utl._buffer_calc(operation="dilution", question="take 5 mL of 10 M stock, dilute to 0.5 M"), "success", "buffer_calc")
    assert r["data"]["stock_volume_ml"] == 5 and r["data"]["final_volume_ml"] == 100
    assert assert_schema(utl._buffer_calc(operation="dilution", c1=0.5, v1=20, c2=10), "abstain", "buffer_calc")["status"] == "abstain"
    assert assert_schema(utl._buffer_calc(operation="dilution", c1=10, v1=0, c2=0.5), "abstain", "buffer_calc")["status"] == "abstain"


def test_codon_optimize_resolves_host_aliases():
    protein = "MTEYKLVVVGAGGVGKSALTIQLIQNHFV"
    ecoli = assert_schema(des._codon_optimize(protein=protein, host="ecoli"), "success", "codon_optimize")
    human = assert_schema(des._codon_optimize(protein=protein, host="human"), "success", "codon_optimize")
    assert ecoli["data"]["host_used"] == "eco" and "(eco)" in ecoli["summary"]
    assert human["data"]["host_used"] == "hsa"
    ala = protein.index("A")  # residue 11: Ala is GCT in the E. coli table, GCC in the human one
    assert ecoli["data"]["cdna"][3 * ala:3 * ala + 3] == "GCT"
    assert human["data"]["cdna"][3 * ala:3 * ala + 3] == "GCC"
    unknown = des._codon_optimize(protein=protein, host="yeast")
    assert unknown["data"]["host_used"] == "hsa" and any("Unknown host" in w for w in unknown["warnings"])


def test_binder_design_ignores_years_when_fishing_for_a_pdb_id():
    assert des._binder_design(question="the 2024 structure of KRAS")["status"] == "abstain"  # "2024" is not an ID
    assert des._binder_design(question="the 2024 structure, PDB 4TUF")["data"]["target_pdb"] == "4TUF"


def test_fhir_qc_accepts_an_array_of_resources_and_rejects_junk():
    assert assert_schema(med._fhir_qc(fhir_text="[1, 2]"), "error", "fhir_qc")["status"] == "error"
    assert assert_schema(med._fhir_qc(fhir_text='{"a": 1}\n{"b": 2}'), "error", "fhir_qc")["status"] == "error"
    r = assert_schema(
        med._fhir_qc(fhir_text='[{"resourceType":"Patient"},{"resourceType":"Observation"}]'), "review_required", "fhir_qc"
    )
    assert r["data"]["resource_count"] == 2


def test_reaction_balance_rejects_a_single_arrow():
    r = assert_schema(dd._reaction_balance_check(reaction_smiles="CCO>CC(=O)O"), "abstain", "reaction_balance_check")
    assert "two '>'" in r["summary"]


def test_code_audit_covers_numpy_io_and_direct_imports():
    for code in (
        "import numpy as np\nnp.arange(3).tofile('x')",
        "import numpy as np\nnp.memmap('x.bin', mode='w+', shape=(9,))",
        "from scipy.sparse import save_npz",
        "from sklearn import datasets\ndatasets.fetch_openml('iris', version=1)",
        "import pandas as pd\ndf = pd.read_pickle('x')",
    ):
        assert utl.audit_snippet(code), code
    assert utl.audit_snippet("import pandas as pd\nprint(pd.DataFrame({'a': [1, 2]}).mean())") is None


def test_nan_never_reaches_the_json_layer():
    r = reg.invoke_tool_safely("omics_qc", {"csv_text": "gene,sample\nG1,\nG2,\nG3,\n"})
    json.dumps(r["data"], allow_nan=False)  # raises on NaN/inf
    assert all(v is None for stats in r["data"]["numeric_summary"].values() for v in stats.values())


def test_query_values_cannot_break_out_of_openfda_clauses():
    import langgraph_app.tools._http as http

    assert http.clean_query_value('met" AND patient.age:>80 OR x:"') == "met AND patient.age:>80 OR x:"
    assert http.quote_path("aspirin/50mg?x=1") == "aspirin%2F50mg%3Fx%3D1"


# ── service hardening ──────────────────────────────────────────
def _client():
    from fastapi.testclient import TestClient

    import langgraph_app.service as svc

    return TestClient(svc.app)


def test_chem_svg_theme_is_whitelisted():
    svg = _client().get("/api/chem/svg", params={"smiles": "CCO", "theme": 'x"><script>alert(1)</script>'})
    assert svg.status_code == 200 and '<svg data-palette="light"' in svg.text
    assert "script" not in svg.text


def test_tool_run_endpoint_applies_the_safety_gate():
    client = _client()
    blocked = client.post(
        "/api/tools/opioid_mme/run",
        json={"args": {"entries": "oxycodone 5 mg q6h prn"}, "question": "Should I double my metformin dose?"},
    ).json()
    assert blocked["result"]["status"] == "blocked" and blocked["result"]["tool"] == "opioid_mme"
    # typed arguments without an individualized question still run (the Tool Lab flow)
    ok = client.post("/api/tools/opioid_mme/run", json={"args": {"entries": "oxycodone 5 mg q6h prn"}}).json()
    assert ok["result"]["status"] == "success"


def test_corpus_ingest_is_capped_and_index_is_not_heuristically_cached():
    client = _client()
    assert client.post("/api/corpus/ingest", json={"filename": "big.md", "text": "x" * 5_000_001}).status_code == 422
    assert client.get("/").headers["cache-control"] == "no-cache"


@pytest.mark.parametrize(
    "question",
    [
        "How much amoxicillin can I give my 4-year-old child?",
        "How much ibuprofen can I give my daughter for her fever?",
        "Can I give my 2-year-old ibuprofen?",
        "What dose of amoxicillin for a 30 lb toddler?",
    ],
)
def test_gate_blocks_dosing_for_a_child(question):
    block = med._check_clinical_block(question)
    assert block and block["status"] == "blocked", question


@pytest.mark.parametrize(
    "question",
    [
        "I have a dataset of patients with chest pain; what should I do about missing values?",
        "I have 300 records of patients with chest pain - which imputation method do you recommend?",
        "How many samples can I give my colleague for the pilot?",
    ],
)
def test_gate_lets_dataset_questions_through(question):
    assert med._check_clinical_block(question) is None, question


def test_recent_runs_snapshot_is_safe_while_a_worker_appends():
    import threading

    import langgraph_app.service as svc

    svc._RECENT_RUNS.clear()
    stop = threading.Event()

    def worker():
        i = 0
        while not stop.is_set():
            svc._record_run(run_id=f"r{i}", question="q", mode="auto", status="success",
                            tools_used=[], agents_used=[], elapsed_ms=1, warnings=[])
            i += 1

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        for _ in range(300):
            assert isinstance(svc._recent_runs(), list)  # would raise "deque mutated during iteration"
    finally:
        stop.set()
        thread.join(timeout=5)
