# Journal club: Boltz-2 binding-affinity prediction

Type: internal journal-club note (example evidence shipped with LifeScienceBench). Prepared by the
computational chemistry reading group, 2026-12-01. Statements below reflect our reading of the preprint;
consult the paper for exact benchmark values before citing them.

## What the model does

Boltz-2 (Passaro et al., 2025, "Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction",
bioRxiv) is an open-source deep-learning model that predicts protein-ligand complex structures together
with a binding-affinity estimate. It extends the Boltz-1 structure-prediction model with a dedicated
affinity module, so that a single inference run returns a posed complex and a per-ligand affinity value
instead of requiring a separate simulation per ligand.

## Why it matters for our workflow

Free-energy perturbation (FEP) is accurate but expensive: each ligand series needs days of molecular
dynamics simulation and careful set-up. The Boltz-2 authors report affinity accuracy approaching FEP on
their benchmarks while running orders of magnitude faster on a single GPU. That speed makes affinity
prediction usable as a *triage* step: rank a large series computationally and reserve FEP for the
compounds that survive.

## Caveats we discussed

- Predictions inherit the quality of the structure and pocket model; novel pockets or allosteric sites
  need extra scrutiny.
- Affinity values are model estimates, not measurements; treat them as relative rankings within a
  congeneric series rather than absolute Kd or IC50 values.
- The model has no explicit handling of protonation states, tautomers or metal coordination, so standard
  state enumeration should precede submission.
- It does not predict selectivity across anti-targets or ADME properties; use a separate profiling step.

## Our current policy

Use Boltz-2 for early-priority triage only. No compound advances to synthesis on the basis of a predicted
affinity alone; in-vitro biochemical or biophysical confirmation is always required.
