# Atom-Bond Connectivity Variants in Multivariate QSPR Modeling

Reproducible cheminformatics datasets and machine learning benchmark scripts accompanying:
> **Atom-Bond Connectivity Variants in Multivariate QSPR Modeling: A Comparative Machine Learning, Isomer Resolution, and Applicability Domain Analysis**  
> *Shaikh Ameer Basha* — Department of Mathematics, Bearys Institute of Technology (BIT), Mangalore, Karnataka, India (ORCID: `0000-0003-1641-4614`)

## Repository Contents
* `run_qspr_benchmark.py`: End-to-end Python pipeline computing exact topological invariants ($ABC$, $ABC_4$, $AZI$, $M_1$, $M_2$, $\chi$, $H$, $F$, $W$, Balaban $J$), performing $5 \times 10$-fold cross-validation, Bemis–Murcko scaffold splitting, paired Wilcoxon ablation tests, $Y$-randomization, Leave-One-Out CV on the $18$ octane isomers, TreeSHAP attribution, and Williams leverage Applicability Domain diagnostics.
* `delaney_esol_curated_descriptors.csv`: Curated Delaney ESOL dataset ($N = 1,108$ deduplicated compounds) with canonical SMILES, Murcko scaffolds, experimental $\log S$, $10$ topological invariants, and $5$ RDKit 2D physicochemical descriptors.
* `octane_18_isomers_descriptors.csv`: Complete set of $18$ constitutional isomers of octane ($\mathrm{C_8H_{18}}$, $\mathrm{MW} = 114.23\;\mathrm{g/mol}$) with NIST normal boiling points ($T_b$, $^{\circ}\mathrm{C}$) and computed topological invariants.

## Requirements & Execution
