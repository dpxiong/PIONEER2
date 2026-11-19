import os, pickle

def get_struct_struct_pdbs(structs_to_use, output_dir):
    struct_struct_pdbs = {}
    for interaction in structs_to_use:
        p1, p2 = interaction.split('_')

        if p1 == p2:
            p1_structs = structures[p1+'_'+p2][p1]
            for i, p1_struct in enumerate(p1_structs):
                uniprot_range, pdb_range = p1_struct[1], p1_struct[2]
                if p1_struct[0] == 'PDB':
                    pdb, chain = p1_struct[3], p1_struct[4]
                    struct_struct_pdbs[(p1+'_'+pdb+'_'+chain, p1+'_'+pdb+'_'+chain)] = [uniprot_range, pdb_range, uniprot_range, pdb_range]
                else:
                    struct_struct_pdbs[(p1+'_AF', p1+'_AF')] = [uniprot_range, pdb_range, uniprot_range, pdb_range]

        else:
            p1_structs = structures[p1+'_'+p2][p1]
            p2_structs = structures[p1+'_'+p2][p2]

            if p1_structs[0][0] == 'PDB':
                uniprot_range1, pdb_range1 = p1_structs[0][1], p1_structs[0][2]
                pdb, chain = p1_structs[0][3], p1_structs[0][4]
                p1_file0 = p1+'_'+pdb+'_'+chain
            else:
                p1_file0 = p1+'_AF'

            if p2_structs[0][0] == 'PDB':
                uniprot_range2, pdb_range2 = p2_structs[0][1], p2_structs[0][2]
                pdb, chain = p2_structs[0][3], p2_structs[0][4]
                p2_file0 = p2+'_'+pdb+'_'+chain
            else:
                p2_file0 = p2+'_AF'

            for i, p1_struct in enumerate(p1_structs):
                uniprot_range, pdb_range = p1_struct[1], p1_struct[2]
                if p1_struct[0] == 'PDB':
                    pdb, chain = p1_struct[3], p1_struct[4]
                    struct_struct_pdbs[(p1+'_'+pdb+'_'+chain, p2_file0)] = [uniprot_range, pdb_range, uniprot_range2, pdb_range2]
                else:
                    struct_struct_pdbs[(p1+'_AF', p2_file0)] = [uniprot_range, pdb_range, uniprot_range2, pdb_range2]

            for i, p2_struct in enumerate(p2_structs[1:]):
                uniprot_range, pdb_range = p2_struct[1], p2_struct[2]
                if p2_struct[0] == 'PDB':
                    pdb, chain = p2_struct[3], p2_struct[4]
                    struct_struct_pdbs[(p1_file0, p2+'_'+pdb+'_'+chain)] = [uniprot_range1, pdb_range1, uniprot_range, pdb_range]
                else:
                    struct_struct_pdbs[(p1_file0, p2+'_AF')] = [uniprot_range1, pdb_range1, uniprot_range, pdb_range]
                    
    with open(os.path.join(output_dir, 'struct_struct_pdbs.pkl'), 'wb') as outfile:
        pickle.dump(struct_struct_pdbs, outfile)
