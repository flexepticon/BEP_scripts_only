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
from ase.constraints import FixBondLength, FixBondLengths, Hookean, FixAtoms
import shutil
from BEP.kabsch import kabsch_numpy
from ase.geometry.analysis import Analysis
from ase.geometry import get_distances
from BEP.supplementary import save_neb_results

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

workingdir = './working_dir'
ase_mol1 = read(workingdir + '/start.xyz')
ase_mol2 = read(workingdir + '/final.xyz')
ch = get_ch_bonds(ase_mol1)
restr_ch = FixBondLengths(ch, tolerance=1e-3)

c1 = get_cc_bonds(ase_mol1)
whatever = c1.copy()
print(whatever.shape)
to_delete = np.array([4, 5])
matches = np.all(c1 == to_delete[:, np.newaxis].T, axis=1)
row_idx = np.where(matches)[0][0] 
whatever = np.delete(whatever, row_idx, axis=0)
to_delete = np.array([5, 6])
matches = np.all(c1 == to_delete[:, np.newaxis].T, axis=1)
row_idx = np.where(matches)[0][0] 
whatever = np.delete(whatever, row_idx, axis=0)
to_delete = np.array([5, 11])
matches = np.all(c1 == to_delete[:, np.newaxis].T, axis=1)
row_idx = np.where(matches)[0][0] 
whatever = np.delete(whatever, row_idx, axis=0)
restr_cc = []
for i in range(whatever.shape[0]):
    restr_cc.append(Hookean(whatever[i][0], int(whatever[i][1]), k=10, rt=1.5))

rho = get_rh_o_bonds(ase_mol1)
restr_rho = FixBondLengths(rho, tolerance=1e-3)

oh = get_oh_bonds(ase_mol1)
restr_oh = FixBondLengths(oh, tolerance=1e-3)

co = get_co_bonds(ase_mol1)
restr_co = []
for i in range(co.shape[0]):
    restr_co.append(Hookean(co[i][0], int(co[i][1]), k=10, rt=1.43))

restr1 = [restr_ch, restr_rho, restr_oh] + restr_cc + restr_co



n_im = 8
ase_mol1.set_constraint(restr1)
ase_mol2.set_constraint()
images = [ase_mol1]
for i in range(1, n_im - 1):
    if i < n_im//2 -1:
         r = restr1
    else:
         r = restr1 + [Hookean(4,11, k=5, rt = 0)]
    im = ase_mol1.copy()
    im.set_constraint(r)
    images.append(im)
images.append(ase_mol2)

for image in images:
        calc = mace_mp(model="medium", dispersion=False, 
                      default_dtype="float64", device='cuda')
        image.calc = calc
    
neb = NEB(images, climb=False)
neb.interpolate(method='linear', apply_constraint=True)
neb.interpolate(method='idpp', apply_constraint=True)


#c1 = np.row_stack((c1, get_co_bonds(ase_mol1)))
#c1 = np.row_stack((c1, get_rh_o_bonds(ase_mol1)))
#c1 = np.row_stack((c1, get_cc_bonds(ase_mol1)))
ch = get_ch_bonds(ase_mol1)
restr_ch = FixBondLengths(ch, tolerance=5e-2)

rho = get_rh_o_bonds(ase_mol1)
restr_rho = FixBondLengths(rho, tolerance=5e-2)

oh = get_oh_bonds(ase_mol1)
restr_oh = FixBondLengths(oh, tolerance=5e-2)

co = get_co_bonds(ase_mol1)
restr_co = []
for i in range(co.shape[0]):
    restr_co.append(Hookean(co[i][0], int(co[i][1]), k=10, rt=1.6))

restr_cc = []
for i in range(whatever.shape[0]):
    restr_cc.append(Hookean(whatever[i][0], int(whatever[i][1]), k=30, rt=1.7))

'''cat_o = get_rh_o_bonds(ase_mol1)
cat_o = set([int(el) for el in cat_o.flatten()])
restr_cat_o = FixAtoms(cat_o, tolerance=1e-2)'''

restr1 = [restr_ch, restr_rho, restr_oh] + restr_cc + restr_co
for i in range(1, n_im - 1):
    im = images[i]
    if i < n_im//2 -1:
         r = restr1
    else:
         r = restr1 + [Hookean(4,11, k=10, rt = 0)]
    im.set_constraint(r)

optimizer = FIRE(neb, trajectory=None, maxstep=0.1)
optimizer.run(fmax=2, steps = 5_000)

for i in range(1, n_im - 1):
     images[i].set_constraint()

optimizer = FIRE(neb, trajectory=None, maxstep=0.1)
optimizer.run(fmax=0.5, steps = 5_000)

data = save_neb_results(neb.images, workingdir, 'test_01')