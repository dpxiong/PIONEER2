import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PSIBLAST = BASE_DIR / 'pred/softs/ncbi-blast-2.11.0+/bin/psiblast'
DB = BASE_DIR / 'pred/data/uniprot_db_all/uniprot_all.fasta'

def run_psiblast(prot_seqs, output_dir):
    for prot in prot_seqs:
        tmp_file = os.path.join(output_dir, prot+'.fasta')
        outfile = open(tmp_file, 'w')
        outfile.write('>'+identifier+'\n')
        outfile.write(prot_seqs[prot]+'\n')
        outfile.close()

        command = str(PSIBLAST)+' -query '+tmp_file+' -db '+str(DB)+' -out '+os.path.join(output_dir, prot+'.rawmsa')+' -evalue 0.001 -matrix BLOSUM62 -num_iterations 3 -num_threads 8 -out_ascii_pssm '+os.path.join(output_dir, prot+'.pssm')
        os.system(command)
        os.system('rm '+tmp_file)
