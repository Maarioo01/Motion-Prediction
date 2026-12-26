# Co-MTP (ICRA 2025) - https://github.com/xiaomiaozhang/Co-MTP (commit 8d0937f); checklist B4.
#
# The authors' stack (README): Python 3.8, torch 1.10.1+cu113, DGL 0.7.2 for CUDA 11.3.
# RTX 3090 only: CUDA 11.3 has no sm_120 kernels (5090). A cu128 image would need DGL built
# from source against torch 2.7: DGL's CUDA wheels were served from data.dgl.ai, which no
# longer resolves (2026-12-26), and PyPI has no Linux CUDA builds. The DGL conda package
# used below is still on anaconda.org.
FROM continuumio/miniconda3:24.9.2-0

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git wget libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN conda create -y -n comtp python=3.8 && conda clean -afy
SHELL ["conda", "run", "--no-capture-output", "-n", "comtp", "/bin/bash", "-c"]

# DGL 0.7.2 (CUDA 11.3) from the dglteam channel, which also brings the cudatoolkit 11.3 runtime
# DGL links against (torch's wheel bundles its own, under hashed names). protobuf 3.20 as in the
# README (tensorboard).
RUN conda install -y -c dglteam -c conda-forge dgl-cuda11.3=0.7.2 cudatoolkit=11.3 protobuf=3.20 \
    && conda clean -afy

# Exact local-version torch triplet, then everything else under a constraint so nothing can swap
# it for a default-PyPI build (BUILD_GOTCHAS: "pin the explicit local version").
RUN pip install --no-cache-dir torch==1.10.1+cu113 torchvision==0.11.2+cu113 torchaudio==0.10.1+cu113 \
      -f https://download.pytorch.org/whl/cu113/torch_stable.html \
    && printf 'torch==1.10.1+cu113\ntorchvision==0.11.2+cu113\ntorchaudio==0.10.1+cu113\n' > /tmp/constraints.txt

# Used by the code but missing from requirements.txt: PyG (MessagePassing, softmax), torch_scatter
# (segment_csr), torchmetrics (Metric), tensorboard (SummaryWriter). Versions of the torch-1.10 era.
# setuptools 59.5: torch 1.10's tensorboard module needs distutils.version (gone in setuptools>=60).
RUN pip install --no-cache-dir -c /tmp/constraints.txt -f https://data.pyg.org/whl/torch-1.10.0+cu113.html \
      torch-scatter==2.0.9 torch-sparse==0.6.13 torch-geometric==2.0.4

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt \
      torchmetrics==0.10.3 tensorboard==2.11.2 setuptools==59.5.0

RUN pip check || true
RUN python -c "import torch, dgl, torch_geometric, torch_scatter, torchmetrics, numpy; \
    assert torch.__version__ == '1.10.1+cu113', torch.__version__; \
    print('torch', torch.__version__, 'dgl', dgl.__version__, 'pyg', torch_geometric.__version__, 'numpy', numpy.__version__)"

RUN echo "conda activate comtp" >> /root/.bashrc
ENV PATH=/opt/conda/envs/comtp/bin:$PATH
RUN printf '#!/bin/bash\nset -e\ngit config --global --add safe.directory /workspace 2>/dev/null || true\nexec "$@"\n' \
      > /usr/local/bin/entrypoint.sh && chmod +x /usr/local/bin/entrypoint.sh
WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["/bin/bash"]
