import os, itertools
import pandas as pd
from collections import defaultdict
from utils import *

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PDBRESMAP_PATH = BASE_DIR / 'pred/data/pdbresiduemapping.txt'

def get_model_dict(model_index):
    def test(rows, threshold=0):
        info = []
        information_sets = [set(unzip_res_range(row)) for row in rows]
        cache = information_sets[0]
        valuable = [list(rows.keys())[0]]
        for i, r in zip(rows.keys(), information_sets):
            if i==0: continue
            if len(r-cache) > threshold:
                valuable.append(i)
                cache.update(r)
        return valuable

    indices = list(itertools.chain(*itertools.chain(*pd.DataFrame(model_index.groupby(by=['uniprot'])['uniprot_res'].apply(test)).values)))
    non_redundant = model_index.loc[indices]
    
    model_dict = defaultdict(list)
    for _, row in non_redundant.iterrows():
        model_dict[row['uniprot']].append((row['source'], row['uniprot_res'], row['model_res'], row['PDB'], row['Chain']))
        
    return model_dict

def get_models_to_use(interactions, prot_seqs):
    pdb_model_index = pd.read_csv(str(PDBRESMAP_PATH), sep='\t', keep_default_na=False)
    pdb_model_index['source'] = 'PDB'
    pdb_model_index = pdb_model_index.drop(['UniProtRes', 'UniProtResSecondaryStructure', 'AllResInPDBChainOnPDBBasis'], axis=1)
    pdb_model_index.rename(columns={'MappableResInPDBChainOnUniprotBasis': 'uniprot_res', 
                                    'MappableResInPDBChainOnPDBBasis': 'model_res', 
                                    'UniProt': 'uniprot'}, inplace=True)

    pdb_model_index = pdb_model_index[pdb_model_index['uniprot'].isin(list(prot_seqs.keys()))]
    pdb_model_index['coverage'] = pdb_model_index.apply(lambda x: float(len(unzip_res_range(x['uniprot_res']))) / len(uniprot_seq_dict[x['uniprot']]), axis=1)
    col_order = ['uniprot', 'source', 'coverage', 'PDB', 'Chain', 'uniprot_res', 'model_res']
    pdb_model_index = pdb_model_index[col_order]


    indices = []
    for index, row in pdb_model_index.iterrows():
        tmp_uniprot_res = sorted([int(i) for i in unzip_res_range(row['uniprot_res'])])
        if tmp_uniprot_res[-1] <= len(prot_seqs[row['uniprot']]):
            indices.append(index)
    pdb_model_index = pdb_model_index.loc[indices]

    alphafold_model_index = pd.DataFrame()
    alphafold_model_index['uniprot'] = [p for p in list(prot_seqs.keys())]
    alphafold_model_index['source'] = 'AlphaFold'
    alphafold_model_index['coverage'] = float(1)
    alphafold_model_index['PDB'] = '*'
    alphafold_model_index['Chain'] = '*'
    alphafold_model_index['uniprot_res'] = alphafold_model_index.apply(lambda x: '[%s-%s]' %(1, len(prot_seqs[x['uniprot']])), axis=1)
    alphafold_model_index['model_res'] = alphafold_model_index.apply(lambda x: '[%s-%s]' %(1, len(prot_seqs[x['uniprot']])), axis=1)

    full_model_index = pd.concat([pdb_model_index, alphafold_model_index], ignore_index=True)
    full_model_index = full_model_index.sort_values(['uniprot', 'source', 'coverage'], ascending=[True, False, False])
    
    structs_to_use = {}
    for interaction in interactions:
        p1, p2 = interaction

        tmp_model_index = full_model_index.loc[(full_model_index['uniprot']==p1) | (full_model_index['uniprot']==p2)]
        tmp_model_index = tmp_model_index.sort_values(['uniprot', 'source', 'coverage'], ascending=[True, False, False])

        single_model_dict = get_model_dict(tmp_model_index)

        p1_usable = []
        for model in single_model_dict[p1]:
            p1_usable.append(model)

        if p1 == p2:
            structs_to_use[p1+'_'+p2] = {p1:p1_usable, p2:p1_usable}
        else:
            p2_usable = []
            for model in single_model_dict[p2]:
                p2_usable.append(model)
            structs_to_use[p1+'_'+p2] = {p1:p1_usable, p2:p2_usable}
            
    return structs_to_use
