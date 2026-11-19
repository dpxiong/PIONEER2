import os, sys

def parse_single_dca(prot_len, dca_file):
    coev_scores = np.empty((prot_len, prot_len))
    coev_scores[:] = np.nan
    
    with open(dca_file, 'r') as infile:
        lines = [line for line in infile if line[0] != '#']
        
    assert (prot_len)*(prot_len-1)/2 == len(lines)
    for line in lines:
        line_list = line.strip().split()
        assert int(line_list[0]) < int(line_list[1])
        id1, id2, score = int(line_list[0]), int(line_list[1]), float(line_list[2])
        coev_scores[id1-1, id2-1] = score
        coev_scores[id2-1, id1-1] = score
    for i in range(prot_len):
        for j in range(prot_len):
            if i != j:
                assert not np.isnan(coev_scores[i, j])
            else:
                assert np.isnan(coev_scores[i, j])

    dca_node = {}
    dca_node['max'] = np.nanmax(coev_scores, axis=1)
    dca_node['mean'] = np.nanmean(coev_scores, axis=1)
    dca_node['top10'] = np.mean(np.sort(coev_scores, axis=1)[:,-11:-1], axis=1)
    
    return dca_node, coev_scores


def calculate_single_dca(prot_seqs, msa_uniref90_dir, output_dir, num_threads=8):
    for prot in prot_seqs:
        input_file = os.path.join(msa_uniref90_dir, prot+'.aligned_msa')
        if os.path.exists(input_file):
            os.system('plmdca compute_fn protein %s --max_iterations 500 --num_threads %s --output_dir %s --apc' % (input_file, str(num_threads), output_dir))
            os.system('mfdca compute_fn protein %s --output_dir %s --apc' % (input_file, output_dir))
            
        plmdca_file = os.path.exists(output_dir, 'PLMDCA_apc_fn_scores_'+prot+'.txt')
        if os.path.exists(plmdca_file):
            plmdca_node, plmdca_scores = parse_single_dca(len(prot_seqs[prot]), plmdca_file)
        else:
            plmdca_node = {}
            plmdca_node['max'] = [np.nan for i in range(len(prot_seqs[prot]))]
            plmdca_node['mean'] = [np.nan for i in range(len(prot_seqs[prot]))]
            plmdca_node['top10'] = [np.nan for i in range(len(prot_seqs[prot]))]

            plmdca_scores = np.empty((len(prot_seqs[prot]), len(prot_seqs[prot])))
            plmdca_scores[:] = np.nan

        with open(os.path.join(output_dir, prot+'_plmdca.pkl'), 'wb') as outfile:
            pickle.dump([plmdca_node, plmdca_scores], outfile)
            
        mfdca_file = os.path.exists(output_dir, 'MFDCA_apc_fn_scores_'+prot+'.txt'
        if os.path.exists(mfdca_file):
            mfdca_node, mfdca_scores = parse_single_dca(len(prot_seqs[prot]), mfdca_file)
        else:
            mfdca_node = {}
            mfdca_node['max'] = [np.nan for i in range(len(prot_seqs[prot]))]
            mfdca_node['mean'] = [np.nan for i in range(len(prot_seqs[prot]))]
            mfdca_node['top10'] = [np.nan for i in range(len(prot_seqs[prot]))]

            mfdca_scores = np.empty((len(prot_seqs[prot]), len(prot_seqs[prot])))
            mfdca_scores[:] = np.nan

        with open(os.path.join(output_dir, prot+'_mfdca.pkl'), 'wb') as outfile:
            pickle.dump([mfdca_node, mfdca_scores], outfile)
