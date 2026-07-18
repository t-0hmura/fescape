"""Residue-name tables for ML-region selection (fescout.cvsetup.resolve_ml_atoms).

Names only — no charges (fescout takes the ML-region charge from ``engine.charge``). A residue is a
**ligand** (candidate reactive substrate) iff its name is in none of these sets. Ported from
mlmm_toolkit.core.residue_data (independent repos — the duplication is intentional), reduced to the sets
the selection logic needs. Compare upper-cased names."""
from __future__ import annotations

# Standard + modified amino acids (protonation states, phospho-, D-isomers, termini). Charges dropped.
STANDARD_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLU", "GLN", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "SEC", "PYL",
    "HIP", "HID", "HIE", "ASH", "GLH", "LYN", "ARN", "TYM",
    "SEP", "TPO", "PTR", "S1P", "T1P", "Y1P",
    "H1D", "H2D", "H1E", "H2E",
    "CYX", "CSO", "CSD", "CSX", "OCS", "CYM",
    "MLY", "LLP", "DLY", "KCX",
    "DAL", "DAR", "DSG", "DAS", "DCY", "DGN", "DGL", "DHI", "DIL", "DLE",
    "MED", "DPN", "DPR", "DSN", "DTH", "DTR", "DTY", "DVA",
    "CGU", "CGA", "PCA", "MSE", "OMT",
    "ASA", "CIR", "FOR", "MVA", "IIL", "AIB", "HTN", "SAR", "NMC", "PFF",
    "NFA", "ALY", "AZF", "CNX", "CYF", "HYP",
    # capped termini + generic N/C-terminal residue names
    "CALA", "CARG", "CASN", "CASP", "CCYS", "CCYX", "CGLN", "CGLU", "CGLY", "CHID",
    "CHIE", "CHIP", "CHYP", "CILE", "CLEU", "CLYS", "CMET", "CPHE", "CPRO", "CSER",
    "CTHR", "CTRP", "CTYR", "CVAL", "NHE", "NME", "CTER",
    "NALA", "NARG", "NASN", "NASP", "NCYS", "NCYX", "NGLN", "NGLU", "NGLY", "NHID",
    "NHIE", "NHIP", "NILE", "NLEU", "NLYS", "NMET", "NPHE", "NPRO", "NSER", "NTHR",
    "NTRP", "NTYR", "NVAL", "ACE", "NTER",
}

# Monatomic / small ions (upper-cased; Amber mixed-case aliases fold in via .upper()).
ION = {
    "LI", "NA", "K", "RB", "CS", "TL", "AG", "CU1", "K+", "NA+", "NH4", "H3O+", "HE+", "HZ+",
    "MG", "CA", "SR", "BA", "MN", "FE2", "CO", "NI", "CU", "ZN", "CD", "HG", "PB", "BE",
    "PD", "PT", "SN", "RA", "YB2", "V2+",
    "FE", "AU3", "AL", "GA", "IN", "CE", "CR", "DY", "EU", "EU3", "ER", "GD3", "LA", "LU",
    "ND", "PR", "SM", "TB", "TM", "Y", "PU",
    "U4+", "TH", "HF", "ZR",
    "F", "CL", "BR", "I", "CL-", "IOD",
}

WATER = {"HOH", "WAT", "H2O", "DOD", "TIP", "TIP3", "TIP4", "TIP5", "SOL", "SPC", "OPC", "T4E"}

# Protein backbone (main-chain) atom names deleted by ``exclude_backbone`` so only the side chain is ML,
# turning a whole-residue cut (a polar peptide C-N) into a clean Cα-Cβ C-C cut for the link-H.
BACKBONE_ATOMS = {"N", "H", "HN", "H1", "H2", "H3", "CA", "HA", "HA2", "HA3", "C", "O", "OXT"}
# Proline/hydroxyproline: N and Cα are in the ring, so deleting them would cut the ring in two. Keep them
# (delete only the carbonyl C/O) — the cut then leaves the ring intact and exits at Cα-C(=O).
RING_BACKBONE_KEEP = {"PRO", "HYP", "DPR", "CPRO", "NPRO"}
RING_KEEP_ATOMS = {"N", "CA", "HA", "H", "HN", "H1", "H2", "H3"}
