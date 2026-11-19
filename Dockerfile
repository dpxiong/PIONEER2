FROM rockylinux:9.5

RUN conda create -n pioneer2 python=3.9 && \
    conda run -n pioneer2 conda install numpy=1.26.4 && \
    conda run -n pioneer2 conda install pandas=2.2.3 && \
    conda run -n pioneer2 conda install -c pytorch pytorch=1.12.1 torchvision=0.13.1 torchaudio=0.12.1 cudatoolkit=11.3 && \
    conda run -n pioneer2 conda install -c dglteam dgl-cuda11.3 && \
    conda run -n pioneer2 conda install -c conda-forge scikit-learn=0.24.2 && \
    conda run -n pioneer2 conda install -c conda-forge biopython=1.79 && \
    conda run -n pioneer2 conda install -c salilab dssp=3.0.0 && \
    conda run -n pioneer2 conda install -c bioconda cd-hit=4.8.1 msms=2.6.1
    
RUN conda create -n pydca python=3.7 && \
    conda run -n pydca pip install pydca
    
RUN conda create -n equidock python=3.9.10 && \
    conda run -n equidock conda install -c anaconda cudatoolkit=10.1 && \
    conda run -n equidock conda install -c pytorch pytorch=1.10.2 && \
    conda run -n equidock conda install -c dglteam dgl=0.7.0 && \
    conda run -n equidock conda install numpy=1.22.1 biopandas==0.2.8 pot=0.7.0 && \
    conda run -n equidock conda install rdkit=2021.09.4 dgllife=0.2.8 joblib=1.1.0
    
WORKDIR /app
RUN git clone https://github.com/haiyuan-yu-lab/PIONEER2.git

WORKDIR /app/PIONEER2/pred/softs
RUN wget https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/2.11.0/ncbi-blast-2.11.0+-x64-linux.tar.gz && \
    tar -xzf ncbi-blast-2.11.0+-x64-linux.tar.gz && \
    rm ncbi-blast-2.11.0+-x64-linux.tar.gz
    
RUN git clone https://github.com/octavian-ganea/equidock_public.git && \
    cd equidock_public && \
    git checkout ac2c754
WORKDIR /app/PIONEER2
