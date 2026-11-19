import os, sys

def parse_joined_dca(len1, len2, dca_file):
    coev_scores = np.empty((len1, len2))
    coev_scores[:] = np.nan
    
    with open(dca_file, 'r') as infile:
        lines = [line for line in infile if line[0] != '#']
        
    assert (len1+len2)*(len1+len2-1)/2 == len(lines)
    for line in lines:
        line_list = line.strip().split()
        assert int(line_list[0]) < int(line_list[1])
        id1, id2, score = int(line_list[0]), int(line_list[1]), float(line_list[2])
        if id1 <= len1 and id2 > len1:
            coev_scores[id1-1, id2-len1-1] = score
    assert not np.isnan(coev_scores).any()

    joined_dca = {}
    p1_max = np.nanmax(coev_scores, axis=1)
    p2_max = np.nanmax(coev_scores, axis=0)
    if p1 != p2:
        joined_dca['max'] = [p1_max, p2_max]
    else:
        p1_max = np.maximum(p1_max, p2_max)
        joined_dca['max'] = [p1_max, p1_max]

    p1_mean = np.nanmean(coev_scores, axis=1)
    p2_mean = np.nanmean(coev_scores, axis=0)
    if p1 != p2:
        joined_dca['mean'] = [p1_mean, p2_mean]
    else:
        p1_mean = np.maximum(p1_mean, p2_mean)
        joined_dca['mean'] = [p1_mean, p1_mean]

    p1_top10 = np.mean(np.sort(coev_scores, axis=1)[:,-10:], axis=1)
    p2_top10 = np.mean(np.sort(coev_scores, axis=0)[-10:,:], axis=0)
    if p1 != p2:
        joined_dca['top10'] = [p1_top10, p2_top10]
    else:
        p1_top10 = np.maximum(p1_top10, p2_top10)
        joined_dca['top10'] = [p1_top10, p1_top10]
    return joined_dca


def calulate_joined_dca(interactions, prot_seqs, msa_dir, output_dir, num_threads=8):
    for interaction in interactions:
        p1, p2 = interaction
        
        input_file = os.path.join(msa_dir, p1+'_'+p2+'.aligned_msa')
        if os.path.exists(input_file):
            os.system('conda run -n pydca plmdca compute_fn protein %s --max_iterations 500 --num_threads %s --output_dir %s --apc' % (input_file, str(num_threads), output_dir))
            os.system('conda run -n pydca mfdca compute_fn protein %s --output_dir %s --apc' % (input_file, output_dir))

        plmdca_file = os.path.exists(output_dir, 'PLMDCA_apc_fn_scores_'+p1+'_'+p2+'.txt')
        if os.path.exists(plmdca_file):
            joined_plmdca = parse_joined_dca(len(prot_seqs[p1]), len(prot_seqs[p2]), plmdca_file)
        else:
            joined_plmdca = {}
            joined_plmdca['max'] = [[np.nan for i in range(len(prot_seqs[p1]))], [np.nan for i in range(len(prot_seqs[p2]))]]
            joined_plmdca['mean'] = [[np.nan for i in range(len(prot_seqs[p1]))], [np.nan for i in range(len(prot_seqs[p2]))]]
            joined_plmdca['top10'] = [[np.nan for i in range(len(prot_seqs[p1]))], [np.nan for i in range(len(prot_seqs[p2]))]]

        with open(os.path.exists(output_dir, p1+'_'+p2+'_plmdca.pkl'), 'wb') as outfile:
            pickle.dump(joined_plmdca, outfile)

        mfdca_file = os.path.exists(output_dir, 'MFDCA_apc_fn_scores_'+p1+'_'+p2+'.txt')
        if os.path.exists(mfdca_file):
            joined_mfdca = parse_joined_dca(len(prot_seqs[p1]), len(prot_seqs[p2]), mfdca_file)
        else:
            joined_mfdca = {}
            joined_mfdca['max'] = [[np.nan for i in range(len(prot_seqs[p1]))], [np.nan for i in range(len(prot_seqs[p2]))]]
            joined_mfdca['mean'] = [[np.nan for i in range(len(prot_seqs[p1]))], [np.nan for i in range(len(prot_seqs[p2]))]]
            joined_mfdca['top10'] = [[np.nan for i in range(len(prot_seqs[p1]))], [np.nan for i in range(len(prot_seqs[p2]))]]

        with open(os.path.exists(output_dir, p1+'_'+p2+'_mfdca.pkl'), 'wb') as outfile:
            pickle.dump(joined_mfdca, outfile)
            