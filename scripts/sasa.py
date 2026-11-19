import os, json
import numpy as np
from tempfile import mkdtemp
from shutil import rmtree
from utils import unzip_res_range, naccess

def srescalc(struct_file, uSASA=-1):
    scratchDir = mkdtemp()
    
    os.system('cp '+struct_file+' '+scratchDir)
    naccess_output = naccess(os.path.join(scratchDir, os.path.basename(struct_file)))
    
    output = []
    for line in naccess_output:
        if line[:3] != 'RES':
            continue

        aa = line[3:7].strip()
        residue_index = line[9:14].strip()
        relative_perc_accessible = float(line[22:28])

        if relative_perc_accessible < uSASA:
            continue
            
        output.append((residue_index, aa, relative_perc_accessible))
        
    rmtree(scratchDir)
    return output

def calculate_sasa(prot_seqs, all_structs, struct_file, output_dir):
    for struct in sorted(all_structs):
        p, p_struct = struct[0], struct[1]

        if p_struct[0] == 'PDB':
            struct_basefile = p+'_'+p_struct[3]+'_'+p_struct[4]+'.pdb'
        else:
            struct_basefile = p+'_AF.pdb'

        uniprot_range, pdb_range = p_struct[1], p_struct[2]
        resmapping = dict(zip(unzip_res_range(pdb_range), unzip_res_range(uniprot_range)))
        
        struct_file = os.path.join(struct_dir, struct_basefile)
        if os.path.exists(struct_file):
            output = srescalc(struct_file)
            SASA = dict([(int(resmapping[q[0]]), q[2]) for q in output])
            SASA = np.array([SASA[r] if r in SASA else np.nan for r in range(1, len(prot_seqs[p])+1)])
        else:
            SASA = np.array([np.nan for r in range(1, len(prot_seqs[p])+1)])
            
        with open(os.path.join(output_dir, struct_basefile[:-4]+'.npy'), 'wb') as outfile:
            np.save(outfile, SASA)
