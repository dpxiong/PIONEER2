import os, re, glob, subprocess
from tempfile import mkdtemp
from shutil import rmtree
from urllib.request import urlopen
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
NACCESS = BASE_DIR / 'pred/softs/naccess2.1.1/naccess'

def unzip_res_range(res_range):
    '''Converts ranges in the form: [2-210] or [3-45,47A,47B,51-67] into lists of strings including all numbers in these ranges in order'''
    res_ranges = res_range.strip()[1:-1].split(',')
    index_list = []
    for r in res_ranges:
        if re.match('.+-.+', r):
            a, b = r.split('-')
            index_list += [str(n) for n in range(int(a), int(b)+1)]
        else:
            index_list.append(r)

    if index_list == ['']:
        return []
    else:
        return index_list
    
def get_pdb(structure):
    scratchDir = mkdtemp()
    try:
        pdb_storage_path = 'https://files.rcsb.org/download/%s.pdb' % structure.upper()
        infile_test = urlopen(pdb_storage_path)
        infile_test.close()
        os.system('wget -q %s -P %s' % (pdb_storage_path, scratchDir))
        pdb_path = [os.path.join(scratchDir, '%s.pdb' % structure.upper())]
    except:
        try:
            pdb_bundle_storage_path = 'https://files.rcsb.org/pub/pdb/compatible/pdb_bundle/%s/%s/%s-pdb-bundle.tar.gz' % (structure[1:3].lower(), structure.lower(), structure.lower())
            infile_test = urlopen(pdb_bundle_storage_path)
            infile_test.close()
            os.system('wget -q %s -P %s' % (pdb_bundle_storage_path, scratchDir))
            pdb_file = os.path.join(scratchDir, '%s-pdb-bundle.tar.gz' % structure.lower())
            os.system('tar -xzf '+pdb_file+' -C '+scratchDir)
            pdb_path = glob.glob(os.path.join(scratchDir, '*'))
        except:
            if scratchDir:
                rmtree(scratchDir)
    return scratchDir, pdb_path


def naccess(pdb_file):
    cwd = os.getcwd()
    os.chdir(os.path.dirname(pdb_file))

    raw_naccess_output = []
    _, _ = subprocess.Popen([str(NACCESS), pdb_file, '-h'], stdout=subprocess.PIPE, stderr=subprocess.PIPE).communicate()
    try:
        raw_naccess_output += open(os.path.splitext(pdb_file)[0]+'.rsa', 'r').readlines()
    except IOError:
        raise IOError('ERROR: Naccess .rsa file was not written. The following command was attempted: %s %s' %(NACCESS, pdb_file))

    os.chdir(cwd)
    return raw_naccess_output
