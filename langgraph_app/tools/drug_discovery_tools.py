"""
LangGraph LifeScienceBench - Drug-discovery chemistry tools (round 2).
Pure-RDKit ADMET-style estimators plus PubChem safety lookups.

Credits for underlying models/filters used here:
- ESOL solubility equation: Delaney, J.S. (2004) J Chem Inf Comput Sci 44:1000
- CNS MPO: Wager et al. (2010) ACS Chem Neurosci 1:435
- BOILED-Egg: Daina & Zoete (2016) ChemMedChem 11:1117 - the two published ellipses
- Lipinski/Veber/Egan rules: respective original authors (RDKit descriptors)
- BRICS fragmentation: Gobbi & Lee (2012) JCIM (BRICS, RDKit port)
- Hazard data: PubChem PUG-VIEW (NCBI)
"""

import math
import re
from typing import Any

from .registry import ToolMeta, register_tool


def _result(tool: str) -> dict[str, Any]:
    return {"tool": tool, "status": "abstain", "summary": "", "data": {}, "warnings": []}


def _parse_smiles_arg(smiles_list: str, kwargs: dict) -> list[str]:
    items = [s.strip() for s in re.split(r"[\n,]+", smiles_list or "") if s.strip()]
    if not items:
        q = kwargs.get("question") or ""
        m = re.search(r"SMILES\s*[:=]\s*(\S+)", q, re.IGNORECASE)
        items = [m.group(1)] if m else []
    return items


def _esol_logs(mol) -> float:
    """Delaney ESOL predicted log(solubility, mol/L)."""
    from rdkit.Chem import Crippen, Descriptors, Lipinski

    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    rb = Lipinski.NumRotatableBonds(mol)
    # AP is Delaney's aromatic proportion: aromatic *atoms* over heavy atoms (not rings)
    ap = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / max(mol.GetNumHeavyAtoms(), 1)
    return round(0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rb - 0.74 * ap, 3)


def _all_invalid(result: dict[str, Any], rows: list[dict[str, Any]]) -> bool:
    """Every input failed to parse: an error, never a success with an empty compound list.

    Rows carry ``valid`` only when they are invalid; a row without the key is a parsed compound.
    """
    if any(r.get("valid", True) for r in rows):
        return False
    result["status"] = "error"
    result["summary"] = f"No valid SMILES ({len(rows)} unparseable input(s))."
    result["data"] = {"n_input": len(rows), "compounds": rows}
    return True


# ── Aqueous solubility (ESOL) ──────────────────────────────────
def _solubility_esol(smiles_list: str = "", **kwargs) -> dict[str, Any]:
    """Predict intrinsic aqueous solubility (Delaney ESOL) from SMILES."""
    result = _result("solubility_esol")
    items = _parse_smiles_arg(smiles_list, kwargs)
    if not items:
        result["summary"] = "Provide SMILES strings to estimate solubility."
        return result

    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors

        RDLogger.logger().setLevel(RDLogger.ERROR)
        rows = []
        for smi in items:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                rows.append({"input": smi, "valid": False})
                continue
            logs = _esol_logs(mol)
            mw = Descriptors.MolWt(mol)
            sol_mol = 10**logs
            sol_g_l = float(f"{sol_mol * mw:.4g}")  # g/L; numerically the same as mg/mL
            cls = ("highly soluble" if logs > 0 else
                   "soluble" if logs > -2 else
                   "moderately soluble" if logs > -4 else
                   "poorly soluble" if logs > -6 else "insoluble")
            rows.append({
                "input": smi,
                "valid": True,
                "canonical_smiles": Chem.MolToSmiles(mol),
                "predicted_logS_mol_per_L": logs,
                "predicted_solubility_g_per_L": sol_g_l,
                "predicted_solubility_mg_per_mL": sol_g_l,
                "class": cls,
            })
        if _all_invalid(result, rows):
            return result
        result["data"] = {"n_input": len(items), "compounds": rows}
        result["status"] = "success"
        ok = [r for r in rows if r.get("valid")]
        first = f"{ok[0]['canonical_smiles']}: {ok[0]['class']} ({ok[0]['predicted_logS_mol_per_L']} logS)" if ok else "-"
        result["summary"] = f"ESOL solubility for {len(ok)}/{len(items)} compounds; {first}"
        result["warnings"].append(
            "ESOL is a regression estimate (median error ~0.7 log units); measure experimentally for real decisions."
        )
    except ImportError:
        result["status"] = "error"
        result["summary"] = "RDKit not installed. Install: pip install rdkit"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="solubility_esol",
        description="Predict aqueous solubility (Delaney ESOL logS, g/L, mg/mL, class) from SMILES.",
        domain="chemistry",
        requires_input=["smiles_list"],
        produces="artifact",
        func=_solubility_esol,
    )
)


# ── Drug-likeness rule panels ──────────────────────────────────
def _druglikeness_panel(smiles_list: str = "", **kwargs) -> dict[str, Any]:
    """Lipinski/Veber/Egan/lead-likeness panels per molecule."""
    result = _result("druglikeness_panel")
    items = _parse_smiles_arg(smiles_list, kwargs)
    if not items:
        result["summary"] = "Provide SMILES strings for drug-likeness profiling."
        return result

    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

        RDLogger.logger().setLevel(RDLogger.ERROR)
        rows = []
        for smi in items:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                rows.append({"input": smi, "valid": False})
                continue
            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            tpsa = rdMolDescriptors.CalcTPSA(mol)
            hbd = Lipinski.NumHDonors(mol)
            hba = Lipinski.NumHAcceptors(mol)
            rotb = Lipinski.NumRotatableBonds(mol)
            rings = rdMolDescriptors.CalcNumRings(mol)

            lipinski_fail = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
            veber_pass = tpsa <= 140 and rotb <= 10
            egan_pass = logp <= 5.88 and tpsa <= 131.6
            leadlike_fail = (
                int(not (250 <= mw <= 450))
                + int(not (2 <= logp <= 4.2))
                + int(hbd > 5)
                + int(hba > 8)
                + int(rotb > 10)
            )

            if lipinski_fail == 0 and veber_pass and leadlike_fail <= 2:
                verdict = "excellent"
            elif lipinski_fail <= 1 and veber_pass:
                verdict = "acceptable"
            else:
                verdict = "flagged"

            rows.append({
                "input": smi,
                "mw": round(mw, 1), "logp": round(logp, 2),
                "tpsa": round(tpsa, 1), "hbd": hbd, "hba": hba, "rotb": rotb, "rings": rings,
                "lipinski_violations": lipinski_fail,
                "veber_pass": veber_pass,
                "egan_pass": egan_pass,
                "leadlike_violations": leadlike_fail,
                "verdict": verdict,
            })

        if _all_invalid(result, rows):
            return result
        n_excellent = sum(1 for r_ in rows if r_.get("verdict") == "excellent")
        result["data"] = {"n_input": len(items), "compounds": rows}
        result["status"] = "success"
        result["summary"] = (
            f"Drug-likeness panel: {n_excellent}/{len(items)} rated excellent "
            "(Lipinski clean, Veber pass, near lead-like)"
        )
        result["warnings"].append(
            "Rules are historical heuristics, not bioavailability guarantees (beyond-Ro5 space excluded by design)."
        )
    except ImportError:
        result["status"] = "error"
        result["summary"] = "RDKit not installed. Install: pip install rdkit"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="druglikeness_panel",
        description="Drug-likeness panels per SMILES: Lipinski Ro5 violations, Veber pass, Egan pass, lead-likeness violations, verdict.",
        domain="chemistry",
        requires_input=["smiles_list"],
        produces="artifact",
        func=_druglikeness_panel,
    )
)


# ── CNS MPO (5-parameter variant) ──────────────────────────────
def _cns_mpo(smiles_list: str = "", **kwargs) -> dict[str, Any]:
    """CNS multiparameter optimization score (Wager 2010; pKa term omitted)."""
    result = _result("cns_mpo")
    items = _parse_smiles_arg(smiles_list, kwargs)
    if not items:
        result["summary"] = "Provide SMILES strings to score CNS MPO."
        return result

    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

        RDLogger.logger().setLevel(RDLogger.ERROR)

        def desc_lin(x, good, bad):
            if x <= good:
                return 1.0
            if x >= bad:
                return 0.0
            return float((bad - x) / (bad - good))

        def desc_tpsa(x):
            if 40 <= x <= 90:
                return 1.0
            if 20 <= x < 40:
                return float((x - 20) / 20)
            if 90 < x <= 120:
                return float((120 - x) / 30)
            return 0.0

        rows = []
        for smi in items:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                rows.append({"input": smi, "valid": False})
                continue
            logp = Descriptors.MolLogP(mol)
            mw = Descriptors.MolWt(mol)
            tpsa = rdMolDescriptors.CalcTPSA(mol)
            hbd = Lipinski.NumHDonors(mol)

            d_logp = desc_lin(logp, 3.0, 5.0)
            d_mw = desc_lin(mw, 360.0, 500.0)
            d_tpsa = desc_tpsa(tpsa)
            d_hbd = max(0.0, 1.0 - (hbd / 3.5))
            total = round(d_logp + d_mw + d_tpsa + d_hbd, 2)

            rows.append({
                "input": smi,
                "valid": True,
                "logp": round(logp, 2), "mw": round(mw, 1), "tpsa": round(tpsa, 1), "hbd": hbd,
                "d_logp": round(d_logp, 2), "d_mw": round(d_mw, 2),
                "d_tpsa": round(d_tpsa, 2), "d_hbd": round(d_hbd, 2),
                "cns_mpo_4param": total,
                "cns_like": total >= 3.0,
            })

        n_cns = sum(1 for r_ in rows if r_.get("cns_like"))
        best = max((r_ for r_ in rows if r_.get("valid")), key=lambda r_: r_.get("cns_mpo_4param", 0), default=None)
        result["data"] = {
            "n_input": len(items),
            "n_cns_like_ge3": n_cns,
            "note": "4-of-the-6 Wager desirabilities (logP, MW, TPSA, HBD); pKa terms omitted",
            "compounds": rows,
        }
        if _all_invalid(result, rows):
            return result
        result["status"] = "success"
        btxt = f"; best {best['input']} ({best['cns_mpo_4param']})" if best else ""
        result["summary"] = f"CNS-MPO(4-param): {n_cns}/{len(items)} score >=3{btxt}"
        result["warnings"].append(
            "Omits pKa/logD desirability terms of the full Wager score - treat as screening guidance only."
        )
    except ImportError:
        result["status"] = "error"
        result["summary"] = "RDKit not installed. Install: pip install rdkit"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="cns_mpo",
        description="CNS multiparameter optimization (Wager-style, 4 desirabilities incl.) per SMILES: score, CNS-like threshold 3.0.",
        domain="chemistry",
        requires_input=["smiles_list"],
        produces="artifact",
        func=_cns_mpo,
    )
)


# ── BOILED-Egg position ────────────────────────────────────────
# The two ellipses of Daina & Zoete (2016), as published with the article (Supporting
# Information, Data S3): (centre TPSA, centre WLOGP, long semi-axis, short semi-axis, angle of
# the long axis from the TPSA axis in degrees).  TPSA includes the S and P contributions and
# WLOGP is the Wildman-Crippen logP - RDKit's MolLogP computes the same descriptor.
_EGG_WHITE = (71.03, 2.29, 71.02, 4.36, -1.05)  # highest probability of gastrointestinal absorption
_EGG_YOLK = (38.07, 3.18, 41.03, 2.78, -0.16)  # highest probability of brain penetration


def _in_egg(tpsa: float, wlogp: float, egg: tuple[float, ...]) -> bool:
    ct, cw, long, short, degrees = egg
    angle = math.radians(degrees)
    u, v = tpsa - ct, wlogp - cw
    along, across = u * math.cos(angle) + v * math.sin(angle), -u * math.sin(angle) + v * math.cos(angle)
    return (along / long) ** 2 + (across / short) ** 2 <= 1.0


def _boiled_egg_position(smiles_list: str = "", **kwargs) -> dict[str, Any]:
    """Locate compounds in the BOILED-Egg (Daina & Zoete): white = high GI absorption, yolk = brain penetration."""
    result = _result("boiled_egg_position")
    items = _parse_smiles_arg(smiles_list, kwargs)
    if not items:
        result["summary"] = "Provide SMILES strings for BOILED-Egg positioning."
        return result

    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Crippen, rdMolDescriptors

        RDLogger.logger().setLevel(RDLogger.ERROR)

        rows = []
        for smi in items:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                rows.append({"input": smi, "valid": False})
                continue
            tpsa = rdMolDescriptors.CalcTPSA(mol, includeSandP=True)
            wlogp = Crippen.MolLogP(mol)
            in_white = _in_egg(tpsa, wlogp, _EGG_WHITE)
            in_yolk = _in_egg(tpsa, wlogp, _EGG_YOLK)
            rows.append({
                "input": smi,
                "tpsa": round(tpsa, 1),
                "wlogp": round(wlogp, 2),
                "gi_absorption": "high" if in_white else "low",
                "bbb_permeant": "yes" if in_yolk else "no",
                "in_white_egg": in_white,
                "in_yolk": in_yolk,
            })

        if _all_invalid(result, rows):
            return result
        n = len(rows)
        n_hia = sum(1 for r_ in rows if r_.get("in_white_egg"))
        n_bbb = sum(1 for r_ in rows if r_.get("in_yolk"))
        result["data"] = {
            "n_input": n,
            "n_high_absorption": n_hia,
            "n_bbb_permeant": n_bbb,
            "model": "BOILED-Egg white and yolk ellipses (Daina & Zoete 2016) on TPSA (S and P included) and WLOGP",
            "compounds": rows,
        }
        result["status"] = "success"
        result["summary"] = (
            f"BOILED-Egg: {n_hia}/{n} in the high-GI-absorption white region, {n_bbb}/{n} in the BBB yolk"
        )
        result["warnings"].append(
            "A physicochemical classification, not a measured permeability: directional only, and it does not "
            "predict P-gp substrate status."
        )
    except ImportError:
        result["status"] = "error"
        result["summary"] = "RDKit not installed. Install: pip install rdkit"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="boiled_egg_position",
        description="BOILED-Egg (Daina & Zoete 2016): passive GI absorption (the white) and brain penetration (the yolk) from the published ellipses on TPSA and WLOGP.",
        domain="chemistry",
        requires_input=["smiles_list"],
        produces="artifact",
        func=_boiled_egg_position,
    )
)


# ── BRICS fragmentation ────────────────────────────────────────
def _brics_fragments(smiles: str = "", min_atoms: int = 4, **kwargs) -> dict[str, Any]:
    """Deconstruct molecules into BRICS fragment sets for fragment-based design."""
    result = _result("brics_fragments")
    items = _parse_smiles_arg(smiles, kwargs)
    if not items:
        result["summary"] = "Provide one or more SMILES to fragment."
        return result

    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import BRICS

        RDLogger.logger().setLevel(RDLogger.ERROR)
        all_frags: dict[str, int] = {}
        per_mol = []
        for smi in items:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                per_mol.append({"input": smi, "valid": False})
                continue
            frags = BRICS.BRICSDecompose(mol, keepNonLeafNodes=False, minFragmentSize=min_atoms)
            uniq = sorted(set(frags))
            for f in frags:
                all_frags[f] = all_frags.get(f, 0) + 1
            per_mol.append({"input": smi, "valid": True, "n_fragments": len(frags), "fragments": uniq[:15]})

        if not any(p["valid"] for p in per_mol):
            result["status"] = "error"
            result["summary"] = (
                f"No valid SMILES to fragment ({len(per_mol)} unparseable input(s))."
            )
            result["data"] = {"n_input": len(items), "per_molecule": per_mol}
            return result

        result["data"] = {
            "n_input": len(items),
            "per_molecule": per_mol,
            "unique_fragments_total": len(all_frags),
            "top_shared_fragments": sorted(all_frags.items(), key=lambda x: -x[1])[:12],
        }
        result["status"] = "success"
        result["summary"] = (
            f"BRICS: {sum(p.get('n_fragments', 0) for p in per_mol if isinstance(p, dict))} fragments "
            f"({len(all_frags)} unique) from {len(items)} molecule(s)"
        )
        result["warnings"].append("Fragment SMILES carry BRICS dummy-atom labels ([*]).")
        invalid = [p["input"] for p in per_mol if not p["valid"]]
        if invalid:
            result["warnings"].append(
                f"{len(invalid)} unparseable SMILES skipped: {', '.join(invalid[:5])}"
            )
    except ImportError:
        result["status"] = "error"
        result["summary"] = "RDKit not installed. Install: pip install rdkit"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="brics_fragments",
        description="BRICS deconstruction of SMILES into synthetically-accessible fragments (fragment-library design, R-group mining).",
        domain="chemistry",
        requires_input=["smiles"],
        produces="artifact",
        func=_brics_fragments,
    )
)


# ── Conformer ensemble ─────────────────────────────────────────
def _conformer_ensemble(smiles: str = "", n_confs: int = 25, **kwargs) -> dict[str, Any]:
    """Generate + MMFF-minimize an ETKDG conformer ensemble; report energy stats."""
    result = _result("conformer_ensemble")
    smi = next(iter(_parse_smiles_arg(smiles, kwargs)), "")
    if not smi:
        result["summary"] = "Provide a single SMILES to build a conformer ensemble."
        return result

    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, rdMolDescriptors, rdMolAlign

        base = Chem.MolFromSmiles(smi)
        if base is None or base.GetNumAtoms() == 0:
            result["status"] = "error"
            result["summary"] = f"Invalid SMILES: {smi}"
            return result
        mol = Chem.AddHs(base)

        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        n_requested = max(1, min(int(n_confs), 200))
        cids = AllChem.EmbedMultipleConfs(mol, numConfs=n_requested, params=params)
        if not cids:
            result["status"] = "none"
            result["summary"] = "ETKDG failed to generate conformers for this input."
            return result

        mmff_ok = AllChem.MMFFHasAllMoleculeParams(mol)
        energies = []
        if mmff_ok:
            res = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
            energies = [(cid, float(e)) for cid, (conv, e) in zip(cids, res)]
        else:
            uff_res = AllChem.UFFOptimizeMoleculeConfs(mol, maxIters=2000)
            energies = [(cid, float(e)) for cid, (conv, e) in zip(cids, uff_res)]

        e_vals = [e for _, e in energies]
        emin = min(e_vals)
        rel = sorted(round(e - emin, 3) for _, e in energies)

        # heavy-atom RMS spread between lowest-energy and each conf (first 10)
        rmsds = []
        probe = Chem.RemoveHs(Chem.Mol(mol))
        for cid, _ in energies[:10]:
            try:
                r_ = rdMolAlign.GetBestRMS(Chem.Mol(probe), probe, prbId=cid, refId=min(energies, key=lambda x: x[1])[0])
                rmsds.append(round(r_, 2))
            except Exception:
                continue

        result["data"] = {
            "input": smi,
            "n_requested": n_requested,
            "n_generated": int(len(cids)),
            "forcefield": "MMFF94" if mmff_ok else "UFF (MMFF params unavailable)",
            "energy_min": round(emin, 3),
            "energy_spread_kcal_mol": round(max(rel), 2) if rel else None,
            "relative_energies_lowest10": rel[:10],
            "rmsd_spread_lowest10": rmsds,
            "n_rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        }
        result["status"] = "success"
        result["summary"] = (
            f"{len(cids)} conformer(s) minimized ({result['data']['forcefield']}); "
            f"energy spread {result['data']['energy_spread_kcal_mol']} kcal/mol"
        )
        result["warnings"].append("Gas-phase minimization; solvent and entropy not modeled.")
    except ImportError:
        result["status"] = "error"
        result["summary"] = "RDKit not installed. Install: pip install rdkit"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="conformer_ensemble",
        description="Generate an ETKDG conformer ensemble and MMFF-minimize it: energies, spread, RMS diversity, rotatable bonds.",
        domain="chemistry",
        requires_input=["smiles"],
        produces="artifact",
        func=_conformer_ensemble,
    )
)


# ── Reaction balance check ─────────────────────────────────────
def _reaction_balance_check(reaction_smiles: str = "", **kwargs) -> dict[str, Any]:
    """Check atom balance across a reaction SMARTS/SMILES (reactants>agents>products)."""
    result = _result("reaction_balance_check")
    rxn = reaction_smiles or (kwargs.get("question") or "").strip()
    if ">" not in rxn:
        result["summary"] = 'Provide a reaction SMILES like "CCO.O>>CC(=O)O" (reactants>agents>products).'
        return result

    try:
        from collections import Counter

        from rdkit import Chem

        parts = rxn.split(">")
        if len(parts) != 3:
            # a single arrow ("A>B") would silently file the products under "agents"
            result["summary"] = (
                f"Expected two '>' in the reaction SMILES (reactants>agents>products), got '{rxn}'. "
                'Use "CCO.O>>CC(=O)O", or "A>>B" when there are no agents.'
            )
            return result
        left, _agents, right = parts

        def side_counts(side: str) -> tuple[Counter, list[str]]:
            counter: Counter = Counter()
            invalid = []
            for part in side.split("."):
                part = part.strip()
                if not part:
                    continue
                mol = Chem.MolFromSmiles(part) or Chem.MolFromSmarts(part)
                if mol is None:
                    invalid.append(part)
                    continue
                for atom in mol.GetAtoms():
                    if atom.GetAtomicNum() > 0:
                        counter[atom.GetSymbol()] += 1
            return counter, invalid

        lc, linv = side_counts(left)
        rc, rinv = side_counts(right)
        if not lc and not rc:
            # all() over an empty diff would certify unparseable input as "balanced"
            result["summary"] = (
                f"Could not parse any reactant or product from '{rxn}'. "
                'Provide a reaction SMILES like "CCO.O>>CC(=O)O" (reactants>agents>products).'
            )
            result["data"] = {"unparsed_parts": linv + rinv}
            return result
        if linv or rinv:
            result["warnings"].append(
                "Unparsed components were excluded from the balance check: "
                + ", ".join(linv + rinv)
            )

        elements = sorted(set(lc) | set(rc))
        diffs = {el: rc.get(el, 0) - lc.get(el, 0) for el in elements}
        balanced = all(v == 0 for v in diffs.values())

        result["data"] = {
            "reactant_elements": dict(lc),
            "product_elements": dict(rc),
            "element_diff_products_minus_reactants": diffs,
            "balanced": balanced,
            "unparsed_parts": linv + rinv,
        }
        result["status"] = "success"
        if balanced:
            result["summary"] = "Reaction is atom-balanced."
        else:
            off = ", ".join(f"{k}:{v:+d}" for k, v in sorted(diffs.items()) if v != 0)
            result["summary"] = f"NOT balanced ({off}). Check stoichiometry or missing co-products/by-products."
        result["warnings"].append("Element-count check only - charge/redox and mapping are not validated.")
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="reaction_balance_check",
        description='Atom-balance check for a reaction SMILES (reactants>agents>products): per-element differences and verdict.',
        domain="chemistry",
        requires_input=["reaction_smiles"],
        produces="artifact",
        func=_reaction_balance_check,
    )
)


# ── PubChem hazard card ────────────────────────────────────────
def _chem_hazards_pubchem(cid_or_name: str = "", **kwargs) -> dict[str, Any]:
    """Fetch GHS hazard statements for a compound via PubChem PUG-VIEW."""
    from ._http import get_json, error_result, quote_path

    result = _result("chem_hazards_pubchem")
    ident = (cid_or_name or (kwargs.get("question") or "").strip()).strip()
    key = "cid" if re.fullmatch(r"\d+", ident) else "name"
    if not ident:
        result["summary"] = "Provide a compound name or CID for hazard lookup."
        return result

    try:
        if key == "name":
            prop = get_json(
                f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{quote_path(ident)}/property/CanonicalSMILES/JSON"
            )
            cid = str(prop["PropertyTable"]["Properties"][0]["CID"])
        else:
            cid = ident

        view = get_json(
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON",
            params={"heading": "GHS Classification"},
            timeout=45,
        )
        sections = (view.get("Record", {}) or {}).get("Section", []) or []
        hazard_texts: list[str] = []
        pictograms: list[str] = []

        def walk(secs):
            for s in secs:
                name = s.get("TOCHeading", "")
                if name in ("GHS Classification", "Hazards Summary", "Safety and Hazards"):
                    for sub in s.get("Section", []) or []:
                        for info in sub.get("Information", []) or []:
                            txt = (info.get("Value") or {}).get("StringWithMarkup")
                            if txt:
                                for sw in txt:
                                    s2 = sw.get("String", "")
                                    if s2 and s2 not in hazard_texts:
                                        hazard_texts.append(s2)
                walk(s.get("Section", []) or [])

        walk(sections)

        joined = " ".join(hazard_texts)
        pictograms = sorted(set(re.findall(r"\b([A-Za-z]+)\s*\((?:GHS\d{2})\)", joined)))

        result["data"] = {
            "query": ident,
            "cid": cid,
            "hazard_statements": hazard_texts[:12],
            "signal_detected": "Danger" if "Danger" in joined else ("Warning" if "Warning" in joined else ""),
            "pictograms": pictograms,
            "ghs_mentions": re.findall(r"GHS\d{2}", joined)[:10],
        }
        result["status"] = "success" if hazard_texts else "none"
        first = hazard_texts[0][:110] if hazard_texts else "no GHS section found"
        result["summary"] = f"PubChem hazards [{cid}]: {first}"
        result["warnings"].append(
            "Safety information aggregated from public sources - consult the authoritative SDS before handling."
        )
    except Exception as e:
        if getattr(getattr(e, "response", None), "status_code", None) == 404:
            # Unknown compound is a valid empty lookup, not an API failure
            result["status"] = "none"
            result["summary"] = f"PubChem has no compound or GHS hazard data for '{ident}'."
            return result
        return error_result("chem_hazards_pubchem", e)

    return result


register_tool(
    ToolMeta(
        name="chem_hazards_pubchem",
        description="PubChem GHS hazard card for a compound (name or CID): hazard statements, signal word, pictogram codes.",
        domain="chemistry",
        requires_input=["cid_or_name"],
        produces="evidence",
        func=_chem_hazards_pubchem,
    )
)
