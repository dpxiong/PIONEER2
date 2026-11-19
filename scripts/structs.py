import os, sys
import pandas as pd
from shutil import rmtree
from utils import *
    
def write_pdb1(pdb, chain_id, uniprot_range, pdb_range, output_file):
    exception = ''
    try:
        tmpDir = ''
        tmpDir, pdb_files_ = get_pdb(pdb)
    except:
        exception = 'case1'
        if tmpDir:
            rmtree(tmpDir)
        return exception

    if pdb_files_ == []:
        exception = 'case2'
        if tmpDir:
            rmtree(tmpDir)
        return exception

    pdb_files = [f for f in pdb_files_ if not f.endswith('.gz')]

    if len(pdb_files) > 1:
        chainidmapping = {}
        for pdb_file in pdb_files:
            if pdb_file.endswith('-chain-id-mapping.txt'):
                with open(pdb_file, 'r') as infile:
                    for line in infile:
                        if 'New chain ID' in line or line == '\n':
                            continue
                        if '.pdb:' in line:
                            pdb_bundle = line[:-2]
                        else:
                            new, original = line.strip().split()
                            chainidmapping[original] = (pdb_bundle, new)

        if chain_id in chainidmapping:
            for pdb_file_ in pdb_files:
                if os.path.basename(pdb_file_) == chainidmapping[chain_id][0]:
                    pdb_file = pdb_file_
            chain_id_in_file = chainidmapping[chain_id][1]
        else:
            exception = 'case3'
            if tmpDir:
                rmtree(tmpDir)
            return exception

    else:
        pdb_file = pdb_files[0]
        chain_id_in_file = chain_id

    with open(pdb_file, 'r') as infile:
        file_content = infile.readlines()

    mapping = dict(zip(unzip_res_range(pdb_range), unzip_res_range(uniprot_range)))
    
    with open(output_file, 'w') as outfile:
        for line in file_content:
            if line.startswith('ATOM') or (line.startswith('HETATM') and line[17:20] != 'HOH'):
                if line[21] == chain_id_in_file and line[22:27].strip() in mapping:
                    if line[16] == ' ':
                        outfile.write(line)
                    elif line[16] == 'A':
                        outfile.write(line[:16]+' '+line[17:])
            if line.startswith('TER') and line[21] == chain_id_in_file:
                break
            if line.startswith('ENDMDL'):
                break

    if os.path.getsize(output_file) == 0:
        exception = 'case4'
        os.system('rm '+output_file)
        if tmpDir:
            rmtree(tmpDir)
        return exception

    parser = PDBParser(QUIET=True)
    struct = parser.get_structure('PDB', output_file)
    model = struct[0]
    for chain in model:
        all_atom_ids = []
        for res in chain:
            for atom in res:
                all_atom_ids.append(atom.get_id())

        if len(set(all_atom_ids)) == 1 or len(set(all_atom_ids)) == 2 or len(set(all_atom_ids)) == 3:
            exception = 'case5'
            os.system('rm '+output_file)
    if tmpDir:
        rmtree(tmpDir)
        
    return exception
            
def write_pdb2(pdb_file):
    with open(pdb_file, 'r') as infile:
        file_content = infile.readlines()

    with open(pdb_file, 'w') as outfile:
        for line in file_content:
            if line.startswith('ATOM'):
                outfile.write(line)

def get_structs(all_structs, output_dir):
    for struct in all_structs:
        p, p_struct = struct[0], struct[1]

        if p_struct[0] == 'PDB':
            uniprot_range, pdb_range, pdb, chain_id = p_struct[1], p_struct[2], p_struct[3], p_struct[4]
            output_file = os.path.join(output_dir, p+'_'+pdb+'_'+chain_id+'.pdb')
            write_pdb1(pdb, chain_id, uniprot_range, pdb_range, output_file)

        elif p_struct[0] == 'AlphaFold':
            output_file = os.path.join(output_dir, p+'_AF.pdb')
            os.system('wget -q -O '+output_file+' https://alphafold.ebi.ac.uk/files/AF-'+p+'-F1-model_v6.pdb')
            if os.path.exists(output_file):
                write_pdb2(output_file)
