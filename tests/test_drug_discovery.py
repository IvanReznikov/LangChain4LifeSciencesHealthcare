"""Tests for drug_discovery_tools (chemistry round 2) - fully offline except hazards."""

import pytest

from conftest import assert_schema

import langgraph_app.tools.drug_discovery_tools as dd


ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
ETHANOL = "CCO"


class TestSolubilityEsol:
    def test_aspirin_moderately_soluble(self):
        r = assert_schema(dd._solubility_esol(smiles_list=ASPIRIN), "success", "solubility_esol")
        c = r["data"]["compounds"][0]
        assert c["valid"]
        assert -4 < c["predicted_logS_mol_per_L"] < 0
        assert c["predicted_solubility_g_per_L"] > 0
        # g/L must equal mol/L * MW (180.16)
        expected = (10 ** c["predicted_logS_mol_per_L"]) * 180.16
        assert abs(c["predicted_solubility_g_per_L"] - round(expected, 4)) < 1e-3

    def test_ethanol_more_soluble_than_aspirin(self):
        r = assert_schema(
            dd._solubility_esol(smiles_list=f"{ASPIRIN}\n{ETHANOL}"), "success", "solubility_esol"
        )
        rows = {c["input"]: c for c in r["data"]["compounds"]}
        assert rows[ETHANOL]["predicted_logS_mol_per_L"] > rows[ASPIRIN]["predicted_logS_mol_per_L"]


class TestDruglikenessPanel:
    def test_aspirin_excellent_or_acceptable(self):
        r = assert_schema(dd._druglikeness_panel(smiles_list=ASPIRIN), "success", "druglikeness_panel")
        row = r["data"]["compounds"][0]
        assert row["lipinski_violations"] == 0
        assert row["veber_pass"] is True
        assert row["verdict"] in ("excellent", "acceptable")

    def test_big_fatty_flagged(self):
        big = "CCCCCCCCCCCCCCCCCC(=O)OCCCCCCCCCCCCCCCCCCO"
        r = assert_schema(dd._druglikeness_panel(smiles_list=big), "success", "druglikeness_panel")
        row = r["data"]["compounds"][0]
        assert row["verdict"] == "flagged"
        assert row["lipinski_violations"] >= 2


class TestCnsMpo:
    def test_score_bounds_and_cns_like(self):
        # morphinan-like polar small molecule should not max out; ethanol trivially small
        r = assert_schema(dd._cns_mpo(smiles_list=f"{ETHANOL}\n{ASPIRIN}"), "success", "cns_mpo")
        for c in r["data"]["compounds"]:
            assert 0 <= c["cns_mpo_4param"] <= 4.0
        eth = next(c for c in r["data"]["compounds"] if c["input"] == ETHANOL)
        # tiny + low logP + no HBD... ethanol has 1 HBD; expect decent score
        assert eth["cns_mpo_4param"] >= 2.5

    def test_note_mentions_pka_omission(self):
        r = assert_schema(dd._cns_mpo(smiles_list=ETHANOL), "success", "cns_mpo")
        assert "pKa" in r["data"]["note"]


class TestBoiledEgg:
    def test_fields_present(self):
        r = assert_schema(dd._boiled_egg_position(smiles_list=ASPIRIN), "success", "boiled_egg_position")
        c = r["data"]["compounds"][0]
        assert c["gi_absorption"] in ("high", "low")
        assert c["bbb_permeant"] in ("yes", "no")
        assert isinstance(c["in_white_egg"], bool)

    def test_aspirin_in_white_sucrose_outside(self):
        # aspirin (TPSA~63, cLogP~1.3) sits inside the HIA white ellipse
        r = assert_schema(dd._boiled_egg_position(smiles_list=ASPIRIN), "success", "boiled_egg_position")
        assert r["data"]["compounds"][0]["in_white_egg"] is True
        # very polar sugar (TPSA>100, negative logP) falls outside
        r2 = assert_schema(
            dd._boiled_egg_position(smiles_list="OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O"),
            "success",
            "boiled_egg_position",
        )
        assert r2["data"]["compounds"][0]["in_white_egg"] is False


class TestBricsFragments:
    def test_aspirin_decomposes(self):
        r = assert_schema(dd._brics_fragments(smiles=ASPIRIN), "success", "brics_fragments")
        pm = r["data"]["per_molecule"][0]
        assert pm["valid"] and pm["n_fragments"] >= 1
        import re as _re
        assert all(_re.search(r"\[\d+\*\]", f) for f in pm["fragments"]), "BRICS dummy labels expected"

    def test_shared_fragment_counting(self):
        two_esters = f"{ASPIRIN}\nOC(=O)c1ccccc1"
        r = assert_schema(dd._brics_fragments(smiles=two_esters), "success", "brics_fragments")
        assert r["data"]["unique_fragments_total"] >= 1


class TestConformerEnsemble:
    def test_energies_and_spread(self):
        r = assert_schema(dd._conformer_ensemble(smiles=ETHANOL, n_confs=10), "success", "conformer_ensemble")
        d = r["data"]
        assert d["n_generated"] == 10
        assert d["energy_min"] is not None or d["energy_spread_kcal_mol"] is None
        assert d["n_rotatable_bonds"] in (0, 1)  # ethanol C-O may or may not count

    def test_invalid_smiles_errors(self):
        assert_schema(dd._conformer_ensemble(smiles="not-a-smiles"), {"error", "none"}, "conformer_ensemble")


class TestReactionBalance:
    def test_balanced_esterification(self):
        rxn = "CCO.CC(=O)Cl>>CC(=O)OCC.Cl"
        r = assert_schema(dd._reaction_balance_check(reaction_smiles=rxn), "success", "reaction_balance_check")
        assert r["data"]["balanced"] is True

    def test_unbalanced_detected(self):
        rxn = "CCO>>CC(=O)OCC"  # missing acyl partner and Cl
        r = assert_schema(dd._reaction_balance_check(reaction_smiles=rxn), "success", "reaction_balance_check")
        assert r["data"]["balanced"] is False
        diffs = r["data"]["element_diff_products_minus_reactants"]
        assert any(v != 0 for v in diffs.values())

    def test_requires_gt_sign(self):
        assert_schema(dd._reaction_balance_check(reaction_smiles="CCO.O"), "abstain", "reaction_balance_check")


@pytest.mark.live
class TestChemHazards:
    def test_pubchem_ghs_aspirin(self):
        r = assert_schema(dd._chem_hazards_pubchem(cid_or_name="aspirin"), {"success", "none"}, "chem_hazards_pubchem")
        if r["status"] == "success":
            assert r["data"]["hazard_statements"]
