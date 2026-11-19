import os, pickle
import numpy as np
from protein_physical_chemistry import expasy

def calculate_expasy(prot_seqs, output_dir):
    for prot in prot_seqs:
        seq = prot_seqs[prot]
        d = {}
        for prop in expasy:
            d[prop] = np.array([expasy[prop][aa] if aa in expasy[prop] else np.nan for aa in seq.upper()])
            
        with open(os.path.join(output_dir, identifier+'.pkl'), 'wb') as outfile:
            pickle.dump(d, outfile)
        return d
