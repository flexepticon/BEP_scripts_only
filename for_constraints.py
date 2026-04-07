import numpy as np
from ase.geometry.analysis import Analysis
from ase.constraints import Hookean
from supplementary import delete_row_from_matrix

def create_hookean_constraint(atom_idxs, k, rt=0):
    constraints = []
    for idx in atom_idxs:
        constraints.append(Hookean(idx[0], int(idx[1]), k=k, rt=rt))
    return constraints

def get_oh_bonds(mol):
    ana = Analysis(mol)
    bonds = ana.get_bonds('O', 'H', unique=True)
    bonds = np.array(bonds)
    bonds = bonds[0]
    return bonds

def get_cc_bonds(mol):
    ana = Analysis(mol)
    bonds = ana.get_bonds('C', 'C', unique=True)
    bonds = np.array(bonds)
    bonds = bonds[0]
    return bonds

def get_rh_o_bonds(mol):
    ana = Analysis(mol)
    bonds = ana.get_bonds('Rh', 'O', unique=True)
    bonds = np.array(bonds)
    bonds = bonds[0]
    return bonds

def get_rh_c_bonds(mol):
    ana = Analysis(mol)
    bonds = ana.get_bonds('Rh', 'C', unique=True)
    bonds = np.array(bonds)
    bonds = bonds[0]
    return bonds

def get_rh_rh_bonds(mol):
    ana = Analysis(mol)
    bonds = ana.get_bonds('Rh', 'Rh', unique=True)
    bonds = np.array(bonds)
    bonds = bonds[0]
    return bonds

def get_co_bonds(mol):
    ana = Analysis(mol)
    bonds = ana.get_bonds('C', 'O', unique=True)
    bonds = np.array(bonds)
    bonds = bonds[0]
    return bonds

def get_ch_bonds(mol):
    ana = Analysis(mol)
    bonds = ana.get_bonds('C', 'H', unique=True)
    bonds = np.array(bonds)
    bonds = bonds[0]
    return bonds

def get_all_constraints(ase_mol, exclude= None):
    ch = get_ch_bonds(ase_mol)
    cc = get_cc_bonds(ase_mol)
    rho = get_rh_o_bonds(ase_mol)
    co = get_co_bonds(ase_mol)
    oh = get_oh_bonds(ase_mol)
    rhrh = get_rh_rh_bonds(ase_mol)
    if exclude is not None:
        for row in exclude:
            cc = delete_row_from_matrix(cc, row)
    print(cc)
    constr_ch = create_hookean_constraint(ch, k=10, rt=1.2)
    constr_cc = create_hookean_constraint(cc, k=10, rt=1.55)
    constr_rho = create_hookean_constraint(rho, k=20, rt=2.2)
    constr_rhrh = create_hookean_constraint(rhrh, k=10, rt=2.5)
    carbonyls = []
    hydroxyls = []
    for bond in co:
        if ase_mol.get_distance(bond[0], bond[1]) < 1.4:
            carbonyls.append(np.array([bond[0], bond[1]]))
        else:
            hydroxyls.append(np.array([bond[0], bond[1]]))
    constr_carbonyl = create_hookean_constraint(carbonyls, k=10, rt=1.35)
    constr_hydroxyl = create_hookean_constraint(hydroxyls, k=10, rt=1.55)
    constr_oh = create_hookean_constraint(oh, k=10, rt=1.1)
    constr_rh_c = create_hookean_constraint([[11, 15]], k=10, rt=2.5)
    restr = constr_ch + constr_cc + constr_rho + constr_carbonyl + constr_hydroxyl + constr_oh  + constr_rh_c + constr_rhrh
    return restr