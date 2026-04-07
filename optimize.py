from ase.io import read, write
from ase.optimize import BFGS, LBFGS, FIRE, FIRE2
from argparse import ArgumentParser
from mace.calculators import mace_mp
import numpy as np
from for_constraints import *
def main():
    parser = ArgumentParser(description="Optimize a molecule using ASE and MACE")
    parser.add_argument("--input_file", '-i', help="Path to the input file (e.g., .xyz, .traj)")
    parser.add_argument("--output_file", '-o', help="Path to the output file for the optimized structure")
    parser.add_argument("--index_file", '-n', help="Path to index file")
    
    parser.add_argument("--optimizer", '-opt', choices=["BFGS", "LBFGS", "FIRE", "FIRE2"], default="FIRE", help="Choice of optimizer (default: BFGS)")
    parser.add_argument("--tol", '-t', type=float, default=0.01, help="Tolerance for the optimization (default: 0.01 eV/Å)")
    parser.add_argument("--max_iter", '-maxit', type=int, default=400, help="Maximal number of iterations")
    parser.add_argument("--constraints", '-c', type=str, default=None, help="Types of atoms to constrain. Either 'all', 'cat', or 'none'")
    parser.add_argument("--big_model", '-b', type=str, default='F', help="Whether use big MACE model")
    args = parser.parse_args()

    # Read the molecule
    mol = read(args.input_file)

    # Set up the MACE calculator
    model = 'medium'
    if args.big_model == 'T':
        model = 'large'
    calc =  mace_mp(model=model, dispersion=False, default_dtype="float64", device='cuda')
    mol.set_calculator(calc)

    indices = np.loadtxt(args.index_file)

    constr = None
    if args.constraints == 'cat':
        constr = create_hookean_constraint([[int(indices[2]), int(indices[4])]], 20, 2.3)
        rh_o = get_rh_o_bonds(mol)
        constr = constr + create_hookean_constraint(rh_o, k=5, rt=2.1)
        rhrh = get_rh_rh_bonds(mol)
        constr = constr + create_hookean_constraint(rhrh, k=5, rt=2.45)
        oh = get_oh_bonds(mol)
        constr = constr+ create_hookean_constraint(oh, k = 100, rt = 1.1)
    elif constr == 'all':
        constr = get_all_constraints(mol)
    if constr is not None:
        mol.set_constraint(constr)



    # Choose the optimizer
    if args.optimizer == "BFGS":
        optimizer = BFGS(mol)
    elif args.optimizer == "LBFGS":
        optimizer = LBFGS(mol)
    elif args.optimizer == "FIRE":
        optimizer = FIRE(mol)
    elif args.optimizer == "FIRE2":
        optimizer = FIRE2(mol)

    # Optimize the molecule
    for i in range(args.max_iter//200):
        optimizer.run(fmax=args.tol, steps = 200)
    if args.max_iter%200 != 0:
        optimizer.run(fmax=args.tol, steps = args.max_iter%200)

    print(f'''
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

Final Gradient is: {optimizer.fmax}

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
'''
    )
    write(args.output_file, mol)

if __name__ == '__main__':
    main()