"""Unit + live tests for chemistry_tools and utility chemistry conversions."""

import pytest

from conftest import assert_schema

import langgraph_app.tools.chemistry_tools as chem
import langgraph_app.tools.utility_tools as utl


ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
IMATINIB_SMILES = "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5"


class TestMolStandardize:
    def test_salt_stripped(self):
        r = assert_schema(
            chem._mol_standardize(smiles=f"{ASPIRIN}.[Na]"), "success", "mol_standardize"
        )
        assert r["data"]["standardized_smiles"] == "CC(=O)Oc1ccccc1C(=O)O"

    def test_invalid_smiles_errors(self):
        assert_schema(chem._mol_standardize(smiles="not-a-smiles"), "error", "mol_standardize")


class TestDescriptorsFPS:
    def test_batch_and_tanimoto(self):
        r = assert_schema(
            chem._descriptors_fps(smiles_list=f"{ASPIRIN}\nOC(=O)c1ccccc1"),
            "success",
            "descriptors_fps",
        )
        assert r["data"]["n_valid"] == 2
        sims = r["data"]["pairwise_tanimoto"]
        assert sims and 0 < sims[0]["tanimoto"] < 1
        # aspirin passes Ro5
        assert r["data"]["ro5_violators"] == []

    def test_ro5_violation_detected(self):
        big = "CCCCCCCCCCCCCCCCCC(=O)OCCCCCCCCCCCCCCCCCCO"
        r = assert_schema(chem._descriptors_fps(smiles_list=big), "success", "descriptors_fps")
        assert len(r["data"]["ro5_violators"]) == 1


class TestSmilesConvert:
    def test_inchikey_roundtrip(self):
        r = assert_schema(utl._smiles_convert(smiles=ASPIRIN), "success", "smiles_convert")
        assert r["data"]["inchikey"] == "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
        assert r["data"]["formula"] == "C9H8O4"


@pytest.mark.live
class TestChemistryAPIs:
    def test_name_to_structure(self):
        r = assert_schema(chem._name_to_structure(name="imatinib"), "success", "name_to_structure")
        assert r["data"]["cid"] == 5291
        assert r["data"]["canonical_smiles"].startswith("CC1=")

    def test_pubchem_query_by_cid(self):
        r = assert_schema(chem._pubchem_query(identifier="2244"), "success", "pubchem_query")
        assert "aspirin" in [s.lower() for s in r["data"].get("synonyms_top10", [])]

    def test_chembl_molecule_activities(self):
        r = assert_schema(chem._chembl_query(chembl_id="CHEMBL941"), "success", "chembl_query")
        assert r["data"]["pref_name"] == "IMATINIB"
        acts = r["data"]["top_activities"]
        assert acts and any(a["pchembl_value"] for a in acts)
