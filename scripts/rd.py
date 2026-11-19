import os, sys
import numpy as np
from Bio.PDB.ResidueDepth import get_surface, residue_depth
from Bio.PDB.PDBParser import PDBParser
from utils import unzip_res_range

def calculate_rd(prot_seqs, all_structs, struct_dir, output_dir):
    for struct in all_structs:
        p, p_struct = struct[0], struct[1]

        if p_struct[0] == 'PDB':
            struct_basefile = p+'_'+p_struct[3]+'_'+p_struct[4]+'.pdb'
        else:
            struct_basefile = p+'_AF.pdb'

        uniprot_range, pdb_range = p_struct[1], p_struct[2]
        resmapping = dict(zip(unzip_res_range(pdb_range), unzip_res_range(uniprot_range)))
        
        struct_file = os.path.join(struct_dir, struct_basefile)
        try:
            parser = PDBParser(QUIET=True)
            struct = parser.get_structure('PDB', struct_file)
            model = struct[0]
            chains = [c for c in model]

            rd_dict = {}
            surface = get_surface(model)
            for res in chains[0]:
                res_id = res.get_id()
                rd_dict[str(res_id[1])+res_id[2].strip()] = residue_depth(res, surface)

            rd = dict([(int(resmapping[k]), rd_dict[k]) for k in rd_dict])
            rd = np.array([rd[r] if r in rd else np.nan for r in range(1, len(prot_seqs[p])+1)])
        except:
            rd = np.array([np.nan for r in range(1, len(prot_seqs[p])+1)])

        with open(os.path.join(output_dir, struct_basefile[:-4]+'.npy', 'wb') as outfile:
            np.save(outfile, rd)
