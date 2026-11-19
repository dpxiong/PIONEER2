# PIONEER2
PIONEER2 is a geometric deep learning-based framework that predicts protein-protein interfaces by integrating structural homologs.

## Building the docker image
PIONEER2 was developed and tested on the Rocky Linux operating system (version 9.5) and Docker (version 29.9.3). After cloning the repository, build the docker image using the following commands:
```
cd PIONEER2
docker build -t pioneer2:latest .
```

## Downloading the required files
The following files are required to run PIONEER2:\
[template_info.pkl](https://pioneer2.yulab.org/downloads)\
[uniprot_all_db.tar.gz](https://pioneer2.yulab.org/downloads)\
[uniref90_db.tar.gz](https://pioneer2.yulab.org/downloads)\
[pdbresiduemapping.txt](https://pioneer2.yulab.org/downloads)\
After downloading the two database archives, extract them before running PIONEER2:
```
tar -xzf uniprot_all_db.tar.gz
tar -xzf uniref90_db.tar.gz
```

## Running PIONEER2
To run the PIONEER2 demo, execute the following commands:
```
cd pred
docker run \
    --volume <DATA_DIR>:/app/PIONEER2/pred/data \
    --gpus all \
    pioneer2:latest \
    python prediction.py test_interactions.txt <RESULT_DIR>
```
Here, <DATA_DIR> should be replaced with the path to the directory containing the downloaded files. <RESULT_DIR> is the directory where the prediction results will be saved.
