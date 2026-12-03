# SOP-MC-004: computational triage of screening hits before synthesis

Type: standard operating procedure (example evidence shipped with LifeScienceBench). Owner: medicinal
chemistry. Version 3.2. This SOP describes the property filters applied in the LifeScienceBench workbench
when a chemist submits a SMILES string for profiling. All descriptors are computed locally with RDKit
(Crippen logP, Ertl TPSA, Lipinski counts).

## 1. Identity and purity

Confirm that the submitted SMILES is the intended structure (standardise salts, keep the largest
fragment) and record the canonical SMILES and InChIKey as the compound identifier in the ELN.

## 2. Drug-likeness filters (Lipinski's rule of 5)

Lipinski et al., Adv Drug Deliv Rev 2001: molecular weight <= 500, octanol-water partition coefficient
cLogP <= 5, hydrogen-bond donors <= 5 and hydrogen-bond acceptors <= 10. Zero or one violation is
compatible with oral absorption in most cases. Two or more violations flag the compound for
"beyond rule-of-5" review rather than automatic rejection.

## 3. Additional shape filters (Veber)

Veber et al., J Med Chem 2002: rotatable bonds <= 10 and topological polar surface area (TPA) <= 140
A^2 favour oral bioavailability in rats. We report TPSA and rotatable-bond count next to the Lipinski
counts in every profile.

## 4. Structural alerts

Flag any PAINS substructure (Baell & Holloway, J Med Chem 2010) as a *review item*. PAINS hits are not
automatically excluded; the medicinal chemist decides whether assay interference is plausible.

## 5. Fragment criteria

For fragment-screening libraries use the rule of 3 (Congreve et al., Drug Discov Today 2003):
molecular weight <= 300, cLogP <= 3 and no more than 3 hydrogen-bond donors and 3 acceptors.

## 6. Escalation

Compounds passing sections 2-4 proceed to the assay-curation checklist (SOP-MC-007). Computational
predictions never substitute for experimental solubility, permeability or stability measurements.
