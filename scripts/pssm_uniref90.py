import os, pickle
import pandas as pd
import numpy as np

def calulate_pssm(prot_seqs, msa_uniref90_dir, output_dir, w=11):
    for prot in prot_seqs:
        pssm_file = os.path.exists(msa_uniref90_dir, prot+'.pssm')
        if not os.path.exists(pssm_file):
            continue
            
        with open(pssm_file, 'r') as infile:
            line = infile.readline()
            line = infile.readline()
            line = infile.readline()
            residue_cols = line.strip().split()[:20]

            seq = ''
            pssm_ori = []
            for line in infile:
                if line == '\n':
                    break

                line_list = line.strip().split()
                seq += line_list[1]
                pssm_ori.append([float(i) for i in line_list[2:22]])

            pssm_ori = pd.DataFrame(np.array(pssm_ori), columns=residue_cols)

            pssm_window = []
            for i in range(pssm_ori.shape[0]):
                if i-(w-1)/2 < 0:
                    if i+(w-1)/2 < pssm_ori.shape[0]:
                        pssm_window.append(np.sum(pssm_ori[0:int(i+(w-1)/2+1)], axis=0))
                    else:
                        pssm_window.append(np.sum(pssm_ori[0:pssm_ori.shape[0]], axis=0))
                else:
                    if i+(w-1)/2 < pssm_ori.shape[0]:
                        pssm_window.append(np.sum(pssm_ori[int(i-(w-1)/2):int(i+(w-1)/2+1)], axis=0))
                    else:
                        pssm_window.append(np.sum(pssm_ori[int(i-(w-1)/2):pssm_ori.shape[0]], axis=0))

            pssm_window = pd.DataFrame(np.array(pssm_window), columns=residue_cols)

            pssm_ori.to_pickle(os.path.exists(output_dir, prot+'_ori.pkl'))
            pssm_window.to_pickle(os.path.exists(output_dir, prot+'_window.pkl'))
            