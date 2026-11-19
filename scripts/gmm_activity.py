import os, sys, json, pickle
import numpy as np
from Bio.PDB import PDBParser

def is_residue(residue):
    try:
        return (residue.get_id()[0] in hetresidue_field) & (residue.resname in residue_dictionary.keys())
    except:
        return False

    
def get_activity(inputs, centers, sqrt_precision_matrix, eps=0.1, covariance_type='full'):
    center_shape = list(centers.shape)
    if covariance_type == 'diag':
        activity = np.exp(-0.5 * np.sum(
            (
                (np.expand_dims(inputs, axis=-1) 
                 - np.reshape(centers, [1] + center_shape)
                ) / np.reshape(eps+centers, [1] + center_shape)
            )**2, axis=-2))
    elif covariance_type == 'full':
        intermediate = np.expand_dims(inputs, axis=-1) - np.reshape(centers, 
                                                                    [1] + center_shape)
        
        intermediate2 = np.sum(
            np.expand_dims(intermediate, axis=-3) *
            np.expand_dims(sqrt_precision_matrix, axis=0),
            axis=-2)
        
        activity = np.exp(-0.5 * np.sum(intermediate2**2, axis=-2))
    return activity


def make_flat(points):
    d = points.shape[-1]
    points = points.reshape([-1, d])
    return points


def get_gmm(all_structs, struct_dir, frame_dir, output_dir):
    struct_basefiles = set()
    for struct in all_structs:
        p, p_struct = struct[0], struct[1]
        if p_struct[0] == 'PDB':
            struct_basefiles.add(p+'_'+p_struct[3]+'_'+p_struct[4]+'.pdb')
        else:
            struct_basefiles.add(p+'_AF.pdb')

    with open('../pred/data/gaussian_kernel_parameters_pdb.pkl', 'rb') as infile:
        gmm_paras = pickle.load(infile)

    aa_centers = gmm_paras['aa_centers']
    aa_sqrt_precision_matrix = gmm_paras['aa_sqrt_precision_matrix']
    atom_centers = gmm_paras['atom_centers']
    atom_sqrt_precision_matrix = gmm_paras['atom_sqrt_precision_matrix']

    for struct_basefile in struct_basefiles:
        local_neighborhood_frames_file = os.path.join(frame_dir, struct_basefile[:-4]+'_local_neighborhood_frames.pkl')

        with open(local_neighborhood_frames_file, 'rb') as infile:
            local_coordinates = pickle.load(infile)

        parser = PDBParser(QUIET=True)
        struct = parser.get_structure('PDB', os.path.join(struct_dir, struct_basefile))
        model = struct[0]

        pdb_ids = []
        chains = [c for c in model]
        for r in chains[0]:
            ind = r.get_id()
            pdb_ids.append(str(ind[1]).strip()+ind[2].strip())

        aa_activity = get_activity(make_flat(local_coordinates['aa_local_coordinates']), aa_centers, aa_sqrt_precision_matrix, eps=0.1, covariance_type='full')
        atom_activity = get_activity(make_flat(local_coordinates['atom_local_coordinates']), atom_centers, atom_sqrt_precision_matrix, eps=0.1, covariance_type='full')

        atom_nums = []
        atom_indices = local_coordinates['atom_indices']
        start = 0
        for i in range(1, atom_indices.shape[0]):
            if atom_indices[i][0] != atom_indices[i-1][0]:
                end = i-1
                atom_nums.append([start, end])
                start = i
        atom_nums.append([start, i])
        
        with open(os.path.join(output_dir, struct_basefile[:-4]+'.pkl'), 'wb') as outfile:
            pickle.dump({'gmm_activities': [aa_activity, atom_activity], 'atom_nums': np.array(atom_nums)}, outfile)
