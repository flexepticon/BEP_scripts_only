from ase.io import read, write
from ase.optimize import BFGS, LBFGS, FIRE, FIRE2, MDMin
from argparse import ArgumentParser
from mace.calculators import mace_mp
import numpy as np
from for_constraints import *
from kabsch import kabsch_numpy
import os
from ase.mep.neb import NEB
from ase.mep.dyneb import DyNEB
from ase.constraints import FixAtoms
from supplementary import save_neb_results

def main():
    parser = ArgumentParser(description="Optimize a molecule using ASE and MACE")
    parser.add_argument("--input_folder", '-i', type = str,  help="Path to folder where input files will be saved")
    parser.add_argument("--output_folder", '-o', type = str, help="Path to folder where results will be saved")
    parser.add_argument("--index_file", '-n', help="Path to index file")

    parser.add_argument("--kabsch", '-ka', default='T', help="Whether to use kabsch method")
    parser.add_argument("--climb", '-ci', default='F', help="Whether to use Climbing Image")
    parser.add_argument("--k_spring", '-kf', type = float, default=0.05, help="Whether to use kabsch method")
    
    parser.add_argument("--optimizer", '-opt', choices=["BFGS", "LBFGS", "FIRE", "FIRE2", "MDMin"], default="FIRE", help="Choice of optimizer (default: BFGS)")
    parser.add_argument("--tol", '-t', type=float, default=0.1, help="Tolerance for the optimization (default: 0.1 eV/Å)")
    parser.add_argument("--max_iter", '-maxit', type=int, default=1000, help="Maximal number of iterations")
    parser.add_argument("--constraints", '-c', type=str, default='all', help="Types of atoms to constrain. Either 'all', 'cat', or 'none'")
    parser.add_argument("--big_model", '-b', type=str, default='F', help="Whether use big MACE model")
    args = parser.parse_args()

    # Set up the MACE calculator
    model = 'medium'
    if args.big_model == 'T':
        model = 'large'

    climb = False
    if args.climb == 'T':
        climb = True

    indices = np.loadtxt(args.index_file)


    
    '''if args.kabsch == 'T':
        coords_start = start.get_scaled_positions()
        coords_final= final.get_scaled_positions()
        r1, t1, rmsd1 = kabsch_numpy(coords_start, coords_final)
        coords_start = coords_start.copy().dot(r1.T)+t1
        start.set_positions(coords_start)'''

    images = []
    files = sorted(list(os.listdir(args.input_folder)))
    print(type(files))
    for file in files:
        if '.xyz' in file:
            img = read(args.input_folder+'/'+file)
            images.append(img)

    for image in images:
        calc = mace_mp(model="medium", dispersion=False, 
                      default_dtype="float64", device='cuda')
        image.calc = calc

    for endpoint in [images[0], images[-1]]:
        endpoint.set_constraint(FixAtoms(indices=[i for i in range(len(endpoint))]))

    constr = create_hookean_constraint([[int(indices[0]), int(indices[2])]], k = 5, rt = 1)
    if args.constraints == 'cat':
        constr = constr + create_hookean_constraint([[int(indices[2]), int(indices[4])]], 20, 2.3)
        rh_o = get_rh_o_bonds(images[0])
        constr = constr + create_hookean_constraint(rh_o, k=5, rt=2.1)
        rhrh = get_rh_rh_bonds(images[0])
        constr = constr + create_hookean_constraint(rhrh, k=5, rt=2.45)
        for i in range(1, len(images)-1):
            images[i].set_constraint(constr.copy())
    elif args.constraints == 'all':
        constr = constr + get_all_constraints(images[0], exclude=[[int(indices[0]), int(indices[3])]])
        n_im = len(images)
        for i in range(1, n_im - 1):
            '''if i < n_im//2:
                r = constr.copy() + [Hookean(int(indices[0]), int(indices[3]), k=4-2*i/(n_im/2), rt = 1.65), Hookean(int(indices[0]), int(indices[2]), k= 4*i/(n_im/2), rt = 1.65)]
            else:
                if i == n_im//2:
                    r = constr.copy() + [Hookean(int(indices[0]), int(indices[2]), k=5, rt = 1.65), Hookean(int(indices[0]), int(indices[3]), k=5, rt = 1.65)]
                else:
                    r = constr.copy() + [Hookean(int(indices[0]), int(indices[2]), k=5+2*(i-n_im/2)/(n_im/2), rt = 1.65)]
            '''
            r = constr.copy()
            images[i].set_constraint(r.copy())

    images[0].set_constraint(FixAtoms(indices=range(len(endpoint))))
    images[-1].set_constraint(FixAtoms(indices=range(len(endpoint))))
    
    neb = DyNEB(images, climb=climb, k = args.k_spring)

    if args.tol >=0.5:
        maxstep = 0.2
    elif args.tol >0.3:
        maxstep = 0.1
    else:
        maxstep = 0.05

        # Choose the optimizer
    if args.optimizer == "BFGS":
        optimizer = BFGS(neb, trajectory=None, maxstep=maxstep)
    elif args.optimizer == "LBFGS":
        optimizer = LBFGS(neb, trajectory=None, maxstep=maxstep)
    elif args.optimizer == "FIRE":
        optimizer = FIRE(neb, trajectory=None, maxstep=maxstep)
    elif args.optimizer == "FIRE2":
        optimizer = FIRE2(neb, trajectory=None, maxstep=maxstep)
    elif args.optimizer == "MDMin":
        optimizer = MDMin(neb, trajectory=None, maxstep=maxstep)

    # Optimize the molecule
    for i in range(args.max_iter//200):
        optimizer.run(fmax=args.tol, steps = 200)
    if args.max_iter%200 != 0:
        optimizer.run(fmax=args.tol, steps = args.max_iter%200)

    print(f'''
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

Converged below: {optimizer.fmax} ! ! !

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
'''
    )
    data = save_neb_results(neb.images, './step_2_prod1/01/NEB_loose', './')

if __name__ == '__main__':
    main()