"""Residue-name + formal-charge tables for ML-region selection and charge (fescout.cvsetup).

A residue is a **ligand** (candidate substrate) iff its name is in none of these tables. The formal charges
give the ML-region total charge from residue integer charges — the physically correct way to charge a
QM/ML region: Σ(formal charge of each residue touching the region) + substrate charge, an INTEGER by
construction (a charged residue's charge lives on its side chain, so `exclude_backbone` keeps it; a neutral
link-H caps a Cα-Cβ cut and changes nothing). Summing the MM PARTIAL charges instead splits a residue's
charge non-integrally across the backbone/side-chain cut and ignores the link-H. Ported from
mlmm_toolkit.core.residue_data (independent repos — the duplication is intentional). Compare upper-cased names."""
from __future__ import annotations

# Amino-acid formal charges (standard + modified; protonation states, phospho-, D-isomers, termini).
AMINO_ACIDS: dict = {
    "ALA": 0, "ARG": +1, "ASN": 0, "ASP": -1, "CYS": 0,
    "GLU": -1, "GLN": 0, "GLY": 0, "HIS": 0, "ILE": 0,
    "LEU": 0, "LYS": +1, "MET": 0, "PHE": 0, "PRO": 0,
    "SER": 0, "THR": 0, "TRP": 0, "TYR": 0, "VAL": 0,
    "SEC": 0, "PYL": +1,
    "HIP": +1, "HID": 0, "HIE": 0, "ASH": 0, "GLH": 0, "LYN": 0, "ARN": 0, "TYM": -1,
    "SEP": -2, "TPO": -2, "PTR": -2, "S1P": -1, "T1P": -1, "Y1P": -1,
    "H1D": 0, "H2D": -1, "H1E": 0, "H2E": -1,
    "CYX": 0, "CSO": 0, "CSD": -1, "CSX": 0, "OCS": -1, "CYM": -1,
    "MLY": +1, "LLP": +1, "DLY": +1, "KCX": -1,
    "DAL": 0, "DAR": +1, "DSG": 0, "DAS": -1, "DCY": 0, "DGN": 0, "DGL": -1, "DHI": 0, "DIL": 0, "DLE": 0,
    "MED": 0, "DPN": 0, "DPR": 0, "DSN": 0, "DTH": 0, "DTR": 0, "DTY": 0, "DVA": 0,
    "CGU": -2, "CGA": -1, "PCA": 0, "MSE": 0, "OMT": 0,
    "ASA": 0, "CIR": 0, "FOR": 0, "MVA": 0, "IIL": 0, "AIB": 0, "HTN": 0, "SAR": 0, "NMC": 0, "PFF": 0,
    "NFA": 0, "ALY": 0, "AZF": 0, "CNX": 0, "CYF": 0, "HYP": 0,
    "CALA": -1, "CARG": 0, "CASN": -1, "CASP": -2, "CCYS": -1, "CCYX": -1, "CGLN": -1, "CGLU": -2,
    "CGLY": -1, "CHID": -1, "CHIE": -1, "CHIP": 0, "CHYP": -1, "CILE": -1, "CLEU": -1, "CLYS": 0,
    "CMET": -1, "CPHE": -1, "CPRO": -1, "CSER": -1, "CTHR": -1, "CTRP": -1, "CTYR": -1, "CVAL": -1,
    "NHE": 0, "NME": 0, "CTER": -1,
    "NALA": +1, "NARG": +2, "NASN": +1, "NASP": 0, "NCYS": +1, "NCYX": +1, "NGLN": +1, "NGLU": 0,
    "NGLY": +1, "NHID": +1, "NHIE": +1, "NHIP": +2, "NILE": +1, "NLEU": +1, "NLYS": +2, "NMET": +1,
    "NPHE": +1, "NPRO": +1, "NSER": +1, "NTHR": +1, "NTRP": +1, "NTYR": +1, "NVAL": +1, "ACE": 0, "NTER": +1,
}

# Monatomic / small-ion formal charges (upper-cased; Amber mixed-case aliases fold in via .upper()).
ION: dict = {
    "LI": +1, "NA": +1, "K": +1, "RB": +1, "CS": +1, "TL": +1, "AG": +1, "CU1": +1,
    "K+": +1, "NA+": +1, "NH4": +1, "H3O+": +1, "HE+": +1, "HZ+": +1,
    "MG": +2, "CA": +2, "SR": +2, "BA": +2, "MN": +2, "FE2": +2, "CO": +2, "NI": +2,
    "CU": +2, "ZN": +2, "CD": +2, "HG": +2, "PB": +2, "BE": +2, "PD": +2, "PT": +2,
    "SN": +2, "RA": +2, "YB2": +2, "V2+": +2,
    "FE": +3, "AU3": +3, "AL": +3, "GA": +3, "IN": +3, "CE": +3, "CR": +3, "DY": +3, "EU": +3, "EU3": +3,
    "ER": +3, "GD3": +3, "LA": +3, "LU": +3, "ND": +3, "PR": +3, "SM": +3, "TB": +3, "TM": +3, "Y": +3, "PU": +3,
    "U4+": +4, "TH": +4, "HF": +4, "ZR": +4,
    "F": -1, "CL": -1, "BR": -1, "I": -1, "CL-": -1, "IOD": -1,
}

WATER = {"HOH", "WAT", "H2O", "DOD", "TIP", "TIP3", "TIP4", "TIP5", "SOL", "SPC", "OPC", "T4E"}

# Name sets (derived from the charge tables) for ligand/standard-residue classification.
STANDARD_AA = frozenset(AMINO_ACIDS)
ION_NAMES = frozenset(ION)

# Protein backbone (main-chain) atom names deleted by ``exclude_backbone`` so only the side chain is ML,
# turning a whole-residue cut (a polar peptide C-N) into a clean Cα-Cβ C-C cut for the link-H.
BACKBONE_ATOMS = {"N", "H", "HN", "H1", "H2", "H3", "CA", "HA", "HA2", "HA3", "C", "O", "OXT"}
# Proline/hydroxyproline: N and Cα are in the ring, so deleting them would cut the ring in two. Keep them
# (delete only the carbonyl C/O) — the cut then leaves the ring intact and exits at Cα-C(=O).
RING_BACKBONE_KEEP = {"PRO", "HYP", "DPR", "CPRO", "NPRO"}
RING_KEEP_ATOMS = {"N", "CA", "HA", "H", "HN", "H1", "H2", "H3"}
