import os, json
import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.DSSP import dssp_dict_from_pdb_file
from utils import unzip_res_range

def ss8to3(ss):
    if ss == 'H' or ss == 'G' or ss == 'I':
        return [1, 0, 0] #'H'
    elif ss == 'B' or ss == 'E':
        return [0, 1, 0] #'E'
    else:
        assert ss == 'T' or ss == 'S' or ss == '-'
        return [0, 0, 1] #'C'
    
def calculate_ss(prot_seqs, all_structs, struct_dir, output_dir):
    for struct in all_structs:
        p, p_struct = struct[0], struct[1]

        if p_struct[0] == 'PDB':
            struct_basefile = p+'_'+p_struct[3]+'_'+p_struct[4]+'.pdb'
        else:
            struct_basefile = struct_dir, p+'_AF.pdb'

        uniprot_range, pdb_range = p_struct[1], p_struct[2]
        resmapping = dict(zip(unzip_res_range(pdb_range), unzip_res_range(uniprot_range)))
        
        struct_file = os.path.join(struct_dir, struct_basefile)
        if os.path.exists(struct_file):
            dssp_tuple = dssp_dict_from_pdb_file(struct_file, DSSP='mkdssp')
            dssp_dict = dssp_tuple[0]
            ss = dict([(int(resmapping[str(k[1][1])+k[1][2].strip()]), dssp_dict[k][1]) for k in dssp_dict])
            ss = np.array([ss8to3(ss[r]) if r in ss else [np.nan, np.nan, np.nan] for r in range(1, len(prot_seqs[p])+1)])
        else:
            ss = np.array([[np.nan, np.nan, np.nan] for r in range(1, len(prot_seqs[p])+1)])
        
        with open(os.path.join(output_dir, struct_basefile[:-4]+'.npy'), 'wb') as outfile:
            np.save(outfile, ss)
