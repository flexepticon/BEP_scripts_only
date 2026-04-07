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



def get_specific_dummy_and_its_neighbors(mol, dumnr, dummy_atomic_num = 0):
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == dummy_atomic_num and atom.GetAtomMapNum() == dumnr:
            neighbors = [nbr.GetIdx() for nbr in atom.GetNeighbors()]
            dummy_idx = atom.GetIdx()
            return dummy_idx, neighbors
    return -1, -1

def connect_two_molecules(mol1, mol2, atom1_idx, atom2_idx, bo = 1):
    if bo ==1:
        order = Chem.rdchem.BondType.SINGLE
    elif bo ==2:
        order = Chem.rdchem.BondType.DOUBLE
    else:
        order = Chem.rdchem.BondType.TRIPLE
    combined = Chem.CombineMols(mol1, mol2)
    offset = mol1.GetNumAtoms()
    rw_combined = Chem.RWMol(combined)
    rw_combined.AddBond(atom1_idx, atom2_idx + offset, order=order)
    return rw_combined.GetMol()

def remove_useless_dummies(mol):
    idx, _ = get_specific_dummy_and_its_neighbors(mol, 0)
    while(idx != -1):
        mol_ = Chem.RWMol(mol)
        mol_.RemoveAtom(idx)
        mol_ = mol_.GetMol()
        idx, _ = get_specific_dummy_and_its_neighbors(mol_, 0)
    return mol_

def replace_specific_dummy(mol, dumnr, target_nr):
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0 and atom.GetAtomMapNum() == dumnr:
            atom.SetAtomicNum(target_nr)

def break_bond(mol, atom1_idx, atom2_idx):
    rw_combined = Chem.RWMol(mol)
    rw_combined.RemoveBond(atom1_idx, atom2_idx)
    return rw_combined.GetMol()

def make_bond(mol, atom1_idx, atom2_idx, bo = 1):
    if bo ==1:
        order = Chem.rdchem.BondType.SINGLE
    elif bo ==2:
        order = Chem.rdchem.BondType.DOUBLE
    else:
        order = Chem.rdchem.BondType.TRIPLE
    rw_combined = Chem.RWMol(mol)
    rw_combined.AddBond(atom1_idx, atom2_idx, order)
    return rw_combined.GetMol()

def prepare_3d(mol, ):
    mol = Chem.AddHs(mol)                    
    AllChem.EmbedMolecule(mol, randomSeed=42)
    return mol

def detect_atoms_stuck_together(mol, start_id):
    queue = [start_id]
    visited = set()
    while len(queue) > 0:
        curr_id = queue[0]
        visited.add(curr_id)
        for neighbor in mol.GetAtomWithIdx(curr_id).GetNeighbors():
            if neighbor.GetIdx() not in visited:
                queue.append(neighbor.GetIdx())
        queue.pop(0)
    return visited

def translate_selected_atoms(mol, translated_id, vector):
    conf = mol.GetConformer()
    dx, dy, dz = vector
    for id in translated_id:
        pos = conf.GetAtomPosition(id)
        conf.SetAtomPosition(id, (pos.x + dx, pos.y + dy, pos.z + dz))
    return mol

def remove_part_of_the_molecule(mol, list_of_ids):
    mol = Chem.RWMol(mol)
    for id in list_of_ids:
        mol.GetAtomWithIdx(id).SetAtomicNum(0)
        mol.GetAtomWithIdx(id).SetAtomMapNum(-1)
    while(get_specific_dummy_and_its_neighbors(mol, -1)[0] != -1):
        id_rem = get_specific_dummy_and_its_neighbors(mol, -1)[0]
        mol.RemoveAtom(id_rem)
    return mol.GetMol()

def optimize_molecule(initial_path, final_path, fmax = 0.25, constraint = None):
    mol =read(initial_path)
    if constraint is not None:
        mol.set_constraint(constraint)
    mol.calc = mace_mp(model="medium", dispersion=False, default_dtype="float64", device='cuda')
    dyn = FIRE(mol, trajectory=None)
    dyn.run(fmax = fmax)
    write(final_path, mol)

def do_neb_job(initial_path, final_path, n_im = 16, preoptimize = False, fmax = 0.25, fmax_opt = 0.05, constraint = None):
    if preoptimize:
        optimize_molecule(initial_path, initial_path, fmax_opt)
        optimize_molecule(final_path, final_path, fmax_opt)
    start = read(initial_path)
    final = read(final_path)
    

    n_images = n_im
    
    images = [start]
    for i in range(1, n_images - 1):
        images.append(start.copy())
    images.append(final)
    
    for i, image in enumerate(images):
        calc = mace_mp(model="medium", dispersion=False, default_dtype="float64", device='cuda')
        image.calc = calc
    neb = NEB(images, climb=False)
    neb.interpolate(method='idpp', apply_constraint=True)
    if constraint is not None:
        start.set_constraint(constraint)
        final.set_constraint(constraint)
    optimizer = BFGS(neb, trajectory=None)
    optimizer.run(fmax=fmax)
    return images

def save_neb_results(images, dest, fname):
    n_images = len(images)
    energies = []
    if fname == './':
        fname = ''
    else:
        if fname not in os.listdir(dest):
            os.mkdir(dest+'/'+fname)

    for i, image in enumerate(images):
        energies.append(image.get_potential_energy())
        write(dest+'/'+fname+f'/image_{str((i+1)//10)+str((i+1)%10)}.xyz', image)


    numbers = np.linspace(1, n_images, n_images)
    df = pd.DataFrame({
    'Frames': numbers,
    'Energy [eV/a]': energies
    })
    df['Energy [kJ/mol]'] = df['Energy [eV/a]']*96.485
    df['Energy [kcal/mol]'] = df['Energy [eV/a]']*23.061
    df['Energy [Ha]'] = df['Energy [eV/a]']*0.03675
    df.to_csv(dest+'/'+fname+f'/energies.csv')

    return df


def extract_submol_by_indices(mol, indices_to_keep):
    rw_mol = Chem.RWMol(Chem.Mol())
    conf = mol.GetConformer()
    new_conf = Chem.Conformer(len(indices_to_keep))
    
    old_to_new = {}
    for new_idx, old_idx in enumerate(indices_to_keep):
        atom = mol.GetAtomWithIdx(old_idx)
        rw_mol.AddAtom(atom)
        old_to_new[old_idx] = new_idx
        # Copy coordinates
        pos = conf.GetAtomPosition(old_idx)
        new_conf.SetAtomPosition(new_idx, pos)
    
    # Add bonds between kept atoms
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        if i in old_to_new and j in old_to_new:
            rw_mol.AddBond(old_to_new[i], old_to_new[j], bond.GetBondType())
    
    # Finalize molecule
    submol = rw_mol.GetMol()
    submol.AddConformer(new_conf)
    
    # Sanitize to ensure proper valences (important for force field)
    Chem.SanitizeMol(submol)
    return submol, old_to_new

def delete_row_from_matrix(matrix, row):
    row = np.array(row)
    if row is not None:
        res = matrix.copy()
        matches = np.all(res == row[:, np.newaxis].T, axis=1)
        if len(np.where(matches)[0]) != 0:
            row_idx = np.where(matches)[0][0] 
            res = np.delete(res, row_idx, axis=0)
            print("deleted row:", row)
    return res