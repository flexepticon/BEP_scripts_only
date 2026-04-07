from rdkit import Chem
from rdkit.Chem import AllChem
import os
import nglview as nv
from ase.calculators.lj import LennardJones
from ase.calculators.emt import EMT
from ase.optimize import BFGS, LBFGS, FIRE, FIRE2
from ase.io import write, read
from ase.mep.neb import NEB
from mace.calculators import mace_mp
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from supplementary import break_bond, make_bond, translate_selected_atoms, detect_atoms_stuck_together, remove_part_of_the_molecule
from supplementary import get_specific_dummy_and_its_neighbors, extract_submol_by_indices, replace_specific_dummy, connect_two_molecules, remove_useless_dummies
    
def generate_input_molecule(r1_smiles_, r2_smiles_, ring1_size_, ring2_size_):
    mol_smiles = 'O=C1[*:3][*:1]2C([*:2][*:4]2)(O)[*:5]1'
    N2_smiles = '[*][N+]=[N-]'
    cat_smiles = 'CC1O[Rh]23(OC(O4)C)([*])OC(O[Rh]24(O1)OC(C)O3)C'
    #1, 2 - actually influence reation pathway

    if r1_smiles_ is not None and '*' in r1_smiles_:
        r1 = Chem.MolFromSmiles(r1_smiles_, sanitize=False)
    else:
        r1 = None

    if r2_smiles_ is not None and '*' in r2_smiles_:
        r2 = Chem.MolFromSmiles(r2_smiles_, sanitize=False)
    else:
        r2 = None

    #3, 4 - ring size
    if ring1_size_ >= 4:
        new_str = 'C'*(ring1_size_-4)
        mol_smiles = mol_smiles.replace('[*:3]', new_str)
    if ring2_size_ >= 3:
        new_str = 'C'*(ring2_size_-3)
        mol_smiles = mol_smiles.replace('[*:4]', new_str)
    
    mol = Chem.MolFromSmiles(mol_smiles, sanitize=False)
    N2_mol = Chem.MolFromSmiles(N2_smiles, sanitize=False)
    cat_mol = Chem.MolFromSmiles(cat_smiles, sanitize=False)

    dummy_indices_mol, _ = get_specific_dummy_and_its_neighbors(mol, 5)
    dummy_indices_n2, neighbors_n2 = get_specific_dummy_and_its_neighbors(N2_mol, 0)
    mol_w_n2 = connect_two_molecules(mol, N2_mol, dummy_indices_mol, neighbors_n2[0])
    mol_w_n2 = remove_useless_dummies(mol_w_n2)

    dummy_indices_mol_w_n2, _ = get_specific_dummy_and_its_neighbors(mol_w_n2, 5)
    dummy_indices_cat, neighbors_cat = get_specific_dummy_and_its_neighbors(cat_mol, 0)
    mol_w_all = connect_two_molecules(mol_w_n2, cat_mol, dummy_indices_mol_w_n2, neighbors_cat[0])
    mol_w_all = remove_useless_dummies(mol_w_all)

    mol_w_all.UpdatePropertyCache(strict=False)
    mol_w_all = Chem.AddHs(mol_w_all)

    if r1 is not None:
        dummy_indices_mol_w_all, _ = get_specific_dummy_and_its_neighbors(mol_w_all, 1)
        dummy_indices_r1, neighbors_r1 = get_specific_dummy_and_its_neighbors(r1, 0)
        mol_w_all = connect_two_molecules(mol_w_all, r1, dummy_indices_mol_w_all, neighbors_r1[0])
        mol_w_all = remove_useless_dummies(mol_w_all)

    if r2 is not None:
        dummy_indices_mol_w_all, _ = get_specific_dummy_and_its_neighbors(mol_w_all, 2)
        dummy_indices_r2, neighbors_r2 = get_specific_dummy_and_its_neighbors(r2, 0)
        mol_w_all = connect_two_molecules(mol_w_all, r2, dummy_indices_mol_w_all, neighbors_r2[0])
        mol_w_all = remove_useless_dummies(mol_w_all)

    id_5, neigh_5 = get_specific_dummy_and_its_neighbors(mol_w_all, 5)
    id_2, neigh_2 = get_specific_dummy_and_its_neighbors(mol_w_all, 2)
    id_1, neigh_1 = get_specific_dummy_and_its_neighbors(mol_w_all, 1)




    reaction_center = None
    diazo_id = None
    cat_id = None


    

    for neigh in neigh_5:
        if neigh in neigh_2 and neigh in neigh_1 and reaction_center is None:
            reaction_center = neigh

        if mol_w_all.GetAtomWithIdx(neigh).GetAtomicNum() == 7 and diazo_id is None:
            diazo_id = neigh
        if mol_w_all.GetAtomWithIdx(neigh).GetAtomicNum() == 45 and cat_id is None:
            cat_id = neigh
       
        
    replace_specific_dummy(mol_w_all, 1, 6)
    replace_specific_dummy(mol_w_all, 2, 6)
    replace_specific_dummy(mol_w_all, 5, 6)

    mol_w_all.UpdatePropertyCache()
    mol_w_all = Chem.AddHs(mol_w_all)
    AllChem.EmbedMolecule(mol_w_all, randomSeed=42)
    start = Chem.Mol(mol_w_all)
    final = Chem.Mol(mol_w_all)
    start = break_bond(start, id_5, cat_id)
    final = break_bond(final, id_5, diazo_id)
    nitrogen_mol_id = detect_atoms_stuck_together(final, diazo_id)
    cat_mol_id = detect_atoms_stuck_together(start, cat_id)
    mol_w_all.GetAtomWithIdx(cat_id).SetAtomMapNum(3)
    mol_w_all.GetAtomWithIdx(reaction_center).SetAtomMapNum(4)



    atom = mol_w_all.GetAtomWithIdx(id_2)  # idx_of_replaced_dummy is the atom that was *:2
    atom.SetNoImplicit(False)  # Allow implicit hydrogens
    atom.SetNumExplicitHs(0)

    mol_w_all.UpdatePropertyCache(strict=False)
    mol_w_all = Chem.AddHs(mol_w_all)
    

    return mol_w_all, (id_1, id_2, id_5, reaction_center, diazo_id, cat_id), nitrogen_mol_id, cat_mol_id 

def generate_step_0(mol_w_all, ids, nitrogen_mol_id, cat_mol_id, factor = 1.5):
    """
    Returns start, final; diazo-compound decomposition
    """
    id_1, id_2, id_5, reaction_center, diazo_id, cat_id = ids
    start = Chem.Mol(mol_w_all)
    final = Chem.Mol(mol_w_all)

    start = break_bond(start, id_5, cat_id)
    final = break_bond(final, id_5, cat_id)

    start.GetBondBetweenAtoms(id_5, diazo_id).SetBondType(Chem.rdchem.BondType.DOUBLE)

    start.UpdatePropertyCache()
    final.UpdatePropertyCache()

    AllChem.EmbedMolecule(start)
    AllChem.EmbedMolecule(final)
    
    start = break_bond(start, id_5, diazo_id)
    conf = start.GetConformer()

    nitrogen_mol_id = detect_atoms_stuck_together(start, diazo_id)
    cat_mol_id = detect_atoms_stuck_together(start, cat_id)

    c_pos = conf.GetAtomPosition(id_5)
    Rh_pos = conf.GetAtomPosition(cat_id)
    N_pos = conf.GetAtomPosition(diazo_id)


    vector_final = np.array((N_pos.x - c_pos.x, N_pos.y - c_pos.y, N_pos.z - c_pos.z))
    start = translate_selected_atoms(start, nitrogen_mol_id, vector_final*factor)

    reaction_center = None
    '''id_5, neigh_5 = get_specific_dummy_and_its_neighbors(mol_w_all, 5)
    id_2, neigh_2 = get_specific_dummy_and_its_neighbors(mol_w_all, 2)
    id_1, neigh_1 = get_specific_dummy_and_its_neighbors(mol_w_all, 1)


    for neigh in neigh_5:
        if neigh in neigh_2 and neigh in neigh_1 and reaction_center is None:
            reaction_center = neigh'''


    start = remove_part_of_the_molecule(start, cat_mol_id)
    final = remove_part_of_the_molecule(final, cat_mol_id)


    return final, start

def generate_step_1(mol_w_all, ids, nitrogen_mol_id, cat_mol_id, factor = 1.5):
    """
    Returns start, final, constratined atom indices; catalyst approaching
    """
    id_1, id_2, id_5, reaction_center, diazo_id, cat_id = ids

    start = Chem.Mol(mol_w_all)
    final = Chem.Mol(mol_w_all)

    start = break_bond(start, id_5, diazo_id)
    final = break_bond(final, id_5, diazo_id)

    start.UpdatePropertyCache()
    final.UpdatePropertyCache()

    AllChem.EmbedMolecule(start)
    start = break_bond(start, id_5, cat_id)
    final.GetBondBetweenAtoms(id_5, cat_id).SetBondType(Chem.rdchem.BondType.DOUBLE)
    AllChem.EmbedMolecule(final)
    conf = start.GetConformer()

    c_pos = conf.GetAtomPosition(id_5)
    Rh_pos = conf.GetAtomPosition(cat_id)
    N_pos = conf.GetAtomPosition(diazo_id)
    c1_pos = conf.GetAtomPosition(id_1)
    c2_pos = conf.GetAtomPosition(id_2)
    rc_pos = conf.GetAtomPosition(reaction_center)


    vector_start = np.array((Rh_pos.x - c_pos.x, Rh_pos.y - c_pos.y, Rh_pos.z - c_pos.z))

    start = translate_selected_atoms(start, cat_mol_id, vector_start*factor)


    start = remove_part_of_the_molecule(start, nitrogen_mol_id)
    final = remove_part_of_the_molecule(final, nitrogen_mol_id)

    c1_id, _= get_specific_dummy_and_its_neighbors(final, 1, 6)
    c2_id, _ = get_specific_dummy_and_its_neighbors(final, 2, 6)
    cat_id, _ = get_specific_dummy_and_its_neighbors(final, 3, 45)
    rc_id, _ = get_specific_dummy_and_its_neighbors(final, 4, 6)
    c5_id, _ = get_specific_dummy_and_its_neighbors(final, 5, 6)


    return start, final, (c1_id, c2_id, c5_id, rc_id, cat_id)

def generate_step_2(mol_w_all, ids, nitrogen_mol_id, cat_mol_id):
    """
    Returns final1, final2, constrained1, constrained 2, with catalyst still attached
    """
    id_1, id_2, id_5, reaction_center, diazo_id, cat_id = ids
    final1 = Chem.Mol(mol_w_all)
    AllChem.EmbedMolecule(final1, randomSeed=42)
    final2 = Chem.Mol(mol_w_all)
    AllChem.EmbedMolecule(final1, randomSeed=42)
    
    final1 = break_bond(final1, id_5, diazo_id)
    final2 = break_bond(final2, id_5, diazo_id)

    final1.GetBondBetweenAtoms(id_5, cat_id).SetBondType(Chem.rdchem.BondType.SINGLE)
    final2.GetBondBetweenAtoms(id_5, cat_id).SetBondType(Chem.rdchem.BondType.SINGLE)
    
    final1 = break_bond(final1, id_1, reaction_center)
    final2 = break_bond(final2, id_2, reaction_center)

    final1 = make_bond(final1, id_1, id_5)
    final2 = make_bond(final2, id_2, id_5)
    
    conf = mol_w_all.GetConformer()
    c_pos = conf.GetAtomPosition(id_5)
    Rh_pos = conf.GetAtomPosition(cat_id)
    N_pos = conf.GetAtomPosition(diazo_id)
    c1_pos = conf.GetAtomPosition(id_1)
    c2_pos = conf.GetAtomPosition(id_2)
    rc_pos = conf.GetAtomPosition(reaction_center)

    final1.GetAtomWithIdx(reaction_center).SetFormalCharge(1)
    final2.GetAtomWithIdx(reaction_center).SetFormalCharge(1)

    final1.UpdatePropertyCache()

    main_mol_ids = []
    for atom in final1.GetAtoms():
        id = atom.GetIdx()
        if id not in cat_mol_id and id not in nitrogen_mol_id:
            main_mol_ids.append(id)

    orig_conf = final1.GetConformer()
    submol, index_map = extract_submol_by_indices(final1, main_mol_ids)
    converged = AllChem.UFFOptimizeMolecule(submol, maxIters=1000)
    opt_conf = submol.GetConformer()

    # Update coordinates for each kept atom
    for old_idx, new_idx in index_map.items():
        new_pos = opt_conf.GetAtomPosition(new_idx)
        orig_conf.SetAtomPosition(old_idx, new_pos)
    
    AllChem.EmbedMolecule(final1)

    final2.UpdatePropertyCache()

    main_mol_ids = []
    for atom in final2.GetAtoms():
        id = atom.GetIdx()
        if id not in cat_mol_id and id not in nitrogen_mol_id:
            main_mol_ids.append(id)

    orig_conf = final2.GetConformer()
    submol, index_map = extract_submol_by_indices(final2, main_mol_ids)
    converged = AllChem.UFFOptimizeMolecule(submol, maxIters=1000)
    opt_conf = submol.GetConformer()

    # Update coordinates for each kept atom
    for old_idx, new_idx in index_map.items():
        new_pos = opt_conf.GetAtomPosition(new_idx)
        orig_conf.SetAtomPosition(old_idx, new_pos)
    
    AllChem.EmbedMolecule(final2)

    final1 = remove_part_of_the_molecule(final1, nitrogen_mol_id)
    final2 = remove_part_of_the_molecule(final2, nitrogen_mol_id)

    c1_id1, _= get_specific_dummy_and_its_neighbors(final1, 1, 6)
    c2_id1, _ = get_specific_dummy_and_its_neighbors(final1, 2, 6)
    cat_id1, _ = get_specific_dummy_and_its_neighbors(final1, 3, 45)
    rc_id1, _ = get_specific_dummy_and_its_neighbors(final1, 4, 6)
    c5_id1, _ = get_specific_dummy_and_its_neighbors(final1, 5, 6)

    c1_id2, _= get_specific_dummy_and_its_neighbors(final2, 1, 6)
    c2_id2, _ = get_specific_dummy_and_its_neighbors(final2, 2, 6)
    cat_id2, _ = get_specific_dummy_and_its_neighbors(final2, 3, 45)
    rc_id2, _ = get_specific_dummy_and_its_neighbors(final2, 4, 6)
    c5_id2, _ = get_specific_dummy_and_its_neighbors(final2, 5, 6)
    
    return final1, final2, (c1_id1, c2_id1, c5_id1, rc_id1, cat_id1), (c1_id2, c2_id2, c5_id2, rc_id2, cat_id2)


def generate_step_3(mol_w_all, ids, nitrogen_mol_id, cat_mol_id, factor = 1):
    """
    Returns final1, final2, constrained1, constrained 2, with catalyst dettached
    """
    id_1, id_2, id_5, reaction_center, diazo_id, cat_id = ids

    final1 = Chem.Mol(mol_w_all)
    final2 = Chem.Mol(mol_w_all)

    final1 = break_bond(final1, id_5, diazo_id)
    final2 = break_bond(final2, id_5, diazo_id)
    
    final1 = break_bond(final1, id_1, reaction_center)
    final2 = break_bond(final2, id_2, reaction_center)

    final1 = make_bond(final1, id_1, id_5)
    final2 = make_bond(final2, id_2, id_5)
    
    conf = mol_w_all.GetConformer()
    
    final1 = break_bond(final1, id_5, reaction_center)
    final2 = break_bond(final2, id_5, reaction_center)
    final1 = make_bond(final1, id_5, reaction_center, bo=1)
    final2 = make_bond(final2, id_5, reaction_center, bo=1)


    
    final1.UpdatePropertyCache()

    main_mol_ids = []
    for atom in final1.GetAtoms():
        id = atom.GetIdx()
        if id not in cat_mol_id and id not in nitrogen_mol_id:
            main_mol_ids.append(id)

    orig_conf = final1.GetConformer()
    submol, index_map = extract_submol_by_indices(final1, main_mol_ids)
    converged = AllChem.UFFOptimizeMolecule(submol, maxIters=1000)
    opt_conf = submol.GetConformer()

    # Update coordinates for each kept atom
    for old_idx, new_idx in index_map.items():
        new_pos = opt_conf.GetAtomPosition(new_idx)
        orig_conf.SetAtomPosition(old_idx, new_pos)
    
    AllChem.EmbedMolecule(final1)

    final2.UpdatePropertyCache()

    main_mol_ids = []
    for atom in final2.GetAtoms():
        id = atom.GetIdx()
        if id not in cat_mol_id and id not in nitrogen_mol_id:
            main_mol_ids.append(id)

    orig_conf = final2.GetConformer()
    submol, index_map = extract_submol_by_indices(final2, main_mol_ids)
    converged = AllChem.UFFOptimizeMolecule(submol, maxIters=1000)
    opt_conf = submol.GetConformer()

    # Update coordinates for each kept atom
    for old_idx, new_idx in index_map.items():
        new_pos = opt_conf.GetAtomPosition(new_idx)
        orig_conf.SetAtomPosition(old_idx, new_pos)
    
    AllChem.EmbedMolecule(final2)

    conf = final1.GetConformer()
    final1 = break_bond(final1, id_5, cat_id)

    c_pos = conf.GetAtomPosition(id_5)
    Rh_pos = conf.GetAtomPosition(cat_id)
    vector_start = np.array((Rh_pos.x - c_pos.x, Rh_pos.y - c_pos.y, Rh_pos.z - c_pos.z))
    final1 = translate_selected_atoms(final1, cat_mol_id, vector_start*factor)

    
    conf = final2.GetConformer()
    final2 = break_bond(final2, id_5, cat_id)

    c_pos = conf.GetAtomPosition(id_5)
    Rh_pos = conf.GetAtomPosition(cat_id)


    vector_start = np.array((Rh_pos.x - c_pos.x, Rh_pos.y - c_pos.y, Rh_pos.z - c_pos.z))
    final2 = translate_selected_atoms(final2, cat_mol_id, vector_start*factor)

    final1 = break_bond(final1, id_5, reaction_center)
    final2 = break_bond(final2, id_5, reaction_center)
    final1 = make_bond(final1, id_5, reaction_center, bo=2)
    final2 = make_bond(final2, id_5, reaction_center, bo=2)

    final1 = remove_part_of_the_molecule(final1, nitrogen_mol_id)
    final2 = remove_part_of_the_molecule(final2, nitrogen_mol_id)

    c1_id1, _= get_specific_dummy_and_its_neighbors(final1, 1, 6)
    c2_id1, _ = get_specific_dummy_and_its_neighbors(final1, 2, 6)
    cat_id1, _ = get_specific_dummy_and_its_neighbors(final1, 3, 45)
    rc_id1, _ = get_specific_dummy_and_its_neighbors(final1, 4, 6)
    c5_id1, _ = get_specific_dummy_and_its_neighbors(final1, 5, 6)

    c1_id2, _= get_specific_dummy_and_its_neighbors(final2, 1, 6)
    c2_id2, _ = get_specific_dummy_and_its_neighbors(final2, 2, 6)
    cat_id2, _ = get_specific_dummy_and_its_neighbors(final2, 3, 45)
    rc_id2, _ = get_specific_dummy_and_its_neighbors(final2, 4, 6)
    c5_id2, _ = get_specific_dummy_and_its_neighbors(final2, 5, 6)
    
    return final1, final2, (c1_id1, c2_id1, c5_id1, rc_id1, cat_id1), (c1_id2, c2_id2, c5_id2, rc_id2, cat_id2)