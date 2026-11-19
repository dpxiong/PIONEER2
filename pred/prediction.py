import os, sys, pickle, argparse, json, copy, requests
import numpy as np
import pandas as pd
import torch, dgl
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from data_generator import load_dataset
from network import Network
sys.path.append('../scripts/')
from compile_struct_graphs import compile_features

with open('config.json') as f:
    config = json.load(f)

config['device'] = torch.device('cuda:0')
net_params = config['net_params']
net_params['init_lr'] = 0.0001
net_params['hidden_dim'] = 128
net_params['clip'] = True

interactions = []
prots = set()
with open(sys.argv[1], 'r') as infile:
    for line in infile:
        line_list = line.strip().split()
        if line_list[0] <= line_list[1]:
            interactions.append((line_list[0], line_list[1]))
        else:
            interactions.append((line_list[1], line_list[0]))
        prots.add(line_list[0])
        prots.add(line_list[1])
result_folder = sys.argv[2]

prot_seqs = {}
for prot in prots:
    url = f"https://rest.uniprot.org/uniprotkb/{prot}.fasta"
    try:
        response = requests.get(url, timeout=100)
        response.raise_for_status()
        lines = response.text.strip().splitlines()
        seq = ''.join(lines[1:])
        prot_seqs[prot] = seq
    except Exception as e:
        print(f'Failed to download {prot}': e)
        sys.exit(1)

if os.path.exists('./features'):
    os.system('rm -r ./features')
os.system('mkdir ./features')

struct_graph_dir = '../pred/features/struct_graphs'
struct_graph_gmm_dir = '../pred/features/struct_graph_gmms'
os.system('mkdir '+struct_graph_dir)
os.system('mkdir '+struct_graph_gmm_dir)
compile_features(interactions, prot_seqs, struct_graph_dir, struct_graph_gmm_dir)

with open('../pred/data/mean_values.pkl', 'rb') as infile:
    mean_values = pickle.load(infile)
    
with open('../pred/data/min_values.pkl', 'rb') as infile:
    min_values = pickle.load(infile)
    
with open('../pred/data/max_values.pkl', 'rb') as infile:
    max_values = pickle.load(infile)

net_params['in_dim_node'] = len(mean_values[0])+net_params['in_dim_gmm']*2
net_params['in_dim_edge'] = len(mean_values[1])
net_params['batch_size'] = 1

model = Network(config)
model = model.to(config['device'])
model.load_state_dict(torch.load('model.dat', map_location=config['device']))
model.eval()

for interaction in interactions:
    pred_dataset = load_dataset([interaction], config['net_params']['batch_size'], 
                                struct_graph_dir, struct_graph_gmm_dir, net_params, mean_values, 
                                min_values, max_values, net_params['frame_aa_Kmax'], net_params['frame_atom_Kmax'], 
                                shuffle=False)
    
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(pred_dataset):
            target_batch_graphs = []
            target_batch_aa_gmms = []
            target_batch_atom_gmms = []
            target_batch_atom_nums = []
            batch_seq_ids = []
            batch_lens = []
            partner_batch_graphs = []
            partner_batch_aa_gmms = []
            partner_batch_atom_gmms = []
            partner_batch_atom_nums = []
            batch_nums = []
            batch_interactions = []
            for ele in batch_data:
                target_batch_graphs.append(ele[0])
                batch_seq_ids.append(ele[1])
                batch_lens.append(ele[2])
                partner_batch_graphs.append(ele[3])
                batch_nums.append(ele[4])
                target_batch_aa_gmms.append(ele[5])
                target_batch_atom_gmms.append(ele[6])
                target_batch_atom_nums.append(ele[7])
                partner_batch_aa_gmms.append(ele[8])
                partner_batch_atom_gmms.append(ele[9])
                partner_batch_atom_nums.append(ele[10])
                batch_interactions.append(ele[11])

            target_batch_graphs = dgl.batch(target_batch_graphs).to(config['device'])
            target_batch_aa_gmms = torch.cat(target_batch_aa_gmms, 0).to(config['device'])
            target_batch_atom_gmms = torch.cat(target_batch_atom_gmms, 0).to(config['device'])
            partner_batch_graphs = dgl.batch(partner_batch_graphs).to(config['device'])
            partner_batch_aa_gmms = torch.cat(partner_batch_aa_gmms, 0).to(config['device'])
            partner_batch_atom_gmms = torch.cat(partner_batch_atom_gmms, 0).to(config['device'])

            if config['net_params']['lap_pos_enc']:
                target_batch_lap_pos_enc = target_batch_graphs.ndata['lap_pos_enc']
                partner_batch_lap_pos_enc = partner_batch_graphs.ndata['lap_pos_enc']
            else:
                target_batch_lap_pos_enc = None
                partner_batch_lap_pos_enc = None

            if config['net_params']['wl_pos_enc']:
                target_batch_wl_pos_enc = target_batch_graphs.ndata['wl_pos_enc']
                partner_batch_wl_pos_enc = partner_batch_graphs.ndata['wl_pos_enc']
            else:
                target_batch_wl_pos_enc = None
                partner_batch_wl_pos_enc = None

            batch_scores = model.forward(target_batch_graphs, target_batch_aa_gmms, target_batch_atom_gmms, copy.deepcopy(target_batch_atom_nums), target_batch_lap_pos_enc, target_batch_wl_pos_enc, partner_batch_graphs, partner_batch_aa_gmms, partner_batch_atom_gmms, copy.deepcopy(partner_batch_atom_nums), partner_batch_lap_pos_enc, partner_batch_wl_pos_enc, batch_nums)
            shapes = batch_scores.size()
            batch_scores = batch_scores.view(shapes[0]*shapes[1])
            
            start, end = 0, batch_nums[0][-1][1]
            batch_scores_ = [batch_scores[start:end+1]]
            for i in range(1, len(batch_nums)):
                start = end+1
                end += batch_nums[i][-1][1]+1
                batch_scores_.append(batch_scores[start:end+1])
                
            for i in range(len(batch_seq_ids)):
                batch_seq_ids_ = batch_seq_ids[i]
                batch_seq_id_indexes = [j for j in range(len(batch_seq_ids_)) if batch_seq_ids_[j] not in batch_seq_ids_[:j]]
                batch_scores_[i] = batch_scores_[i][batch_seq_id_indexes]
                batch_seq_ids[i] = [batch_seq_ids_[j] for j in batch_seq_id_indexes]

            if config['device'].type == 'cuda':
                for i in range(len(batch_scores_)):
                    batch_scores_[i] = batch_scores_[i].detach().cpu().numpy()
            else:
                for i in range(len(batch_scores_)):
                    batch_scores_[i] = batch_scores_[i].detach().numpy()
                    
            for i in range(len(batch_seq_ids)):
                batch_seq_ids_ = copy.deepcopy(batch_seq_ids[i])
                batch_seq_ids_ = sorted(batch_seq_ids_)
                interaction_name = batch_interactions[i]
                
                tmp = {}
                tmp['interaction'] = []
                tmp['index'] = []
                tmp['prob'] = []
                for j in range(len(batch_seq_ids_)):
                    tmp['interaction'].append(interaction_name)
                    tmp['index'].append(batch_seq_ids_[j])
                    tmp['prob'].append(batch_scores_[i][j])
                    
                df = pd.DataFrame(tmp)
                with open(os.path.join(result_folder, interaction_name+'.pkl'), 'wb') as outfile:
                    pickle.dump(df, outfile)
                    
print('done!')
