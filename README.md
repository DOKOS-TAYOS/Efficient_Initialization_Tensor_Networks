# Efficient Finite Initialization with Partial Norms for Tensorized Neural Networks and Tensor Networks Algorithms

This repository contains the implementation and supplementary material for the paper:

> **Efficient Finite Initialization with Partial Norms for Tensorized Neural Networks and Tensor Networks Algorithms**
> Alejandro Mata Ali, Iñigo Perez Delgado, Marina Ristol Roura, Aitor Moreno Fdez. de Leceta
> [arXiv:2309.06577](https://arxiv.org/abs/2309.06577)

An interactive demo is available in the streamlit webpage [https://efficient-initialization-tensor-networks.streamlit.app/](https://efficient-initialization-tensor-networks.streamlit.app/)

## Abstract

We present two algorithms to initialize layers of tensorized neural networks and general tensor network algorithms using partial computations of their Frobenius norms and lineal entrywise norms, depending on the type of tensor network involved. The core of this method is the use of the norm of subnetworks of the tensor network in an iterative way, so that we normalize by the finite values of the norms that led to the divergence or zero norm. In addition, the method benefits from the reuse of intermediate calculations. We have also applied it to the Matrix Product State/Tensor Train (MPS/TT) and Matrix Product Operator/Tensor Train Matrix (MPO/TT-M) layers and have seen its scaling versus the number of nodes, bond dimension, and physical dimension. All code is publicly available.

## Contents

* `Efficient_Finite_Initialization_for_Tensorized_Neural_Networks.pdf`: Preprint of the published paper.
* `tensor_network_normalizer.ipynb`: Jupyter notebook with a full implementation of the proposed initialization methods.
* `figures/`: Directory containing all illustrative figures from the paper.

## Main Features

* Frobenius-norm-based iterative normalization for general tensor networks.
* Entrywise-norm-based normalization for positive tensor networks.
* Compatible with arbitrarily large TNN layers (memory-safe).
* Designed to work with PyTorch layers or stand-alone tensor networks.
* Includes experiments showing scalability with number of nodes, physical and bond dimensions.

## Installation & Requirements

This is research code frozen during manuscript review (see [maintenance](MAINTENANCE.md)).
The following instructions clarify the existing implementation without changing
the algorithms or the original results. The linked hosted demo has not been
independently checked for availability.

### Install from source

Use Git and Python 3.12 (the version used by the existing CI matrix).
From a parent directory for a fresh checkout, use Windows PowerShell:

```powershell
git clone https://github.com/DOKOS-TAYOS/Efficient_Initialization_Tensor_Networks.git
cd Efficient_Initialization_Tensor_Networks
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Linux/Bash:

```bash
git clone https://github.com/DOKOS-TAYOS/Efficient_Initialization_Tensor_Networks.git
cd Efficient_Initialization_Tensor_Networks
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

Stop if installation fails. The requirements file describes the current
checkout, not a fully locked historical experiment environment. PyTorch
wheel availability and CPU/GPU compatibility depend on your platform;
consult its installation documentation if needed. Do not silently relax the
repository requirements to reproduce published measurements.

### Run the local interactive demo

From the checkout root and installed environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

```bash
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit (normally http://localhost:8501).
Select MPS, keep dimensions and node count small, choose a fixed seed and
the normalization method, then press Initialize Layer. Inspect the reported
step count, elapsed time and plots. This is a functional demonstration,
not a new scaling experiment or reproduction of every figure. Stop the
server with Ctrl+C.

### Open the research notebook

Install Jupyter separately into the prepared environment, then open the
actual notebook from the root:

```powershell
.\.venv\Scripts\python.exe -m pip install notebook
.\.venv\Scripts\python.exe -m notebook tensor_network_normalizer.ipynb
```

```bash
.venv/bin/python -m pip install notebook
.venv/bin/python -m notebook tensor_network_normalizer.ipynb
```

Use that environment as the notebook kernel. Read the cells in order and
start with a small example before running any scaling measurements. Keep
the original notebook and figure files unchanged; use a separate copy for
new experiments. Close the server with Ctrl+C when finished.

## Usage and verification

The notebook contains the research examples; the local app uses the MPS and
MPO classes in normalizer_module.py, including the TN_general.normalize
method. The app exposes initialization and norm controls without requiring
a separate notebook session.

For readiness tests, install requirements-dev.txt instead of changing the
existing dependencies and run the test suite:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The commands are checked against the repository paths, manifests and CI
configuration; a fresh installation and interactive notebook/app run remain
unverified by this documentation change.

## Citation

If you use this work, please cite (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{mata2023efficient,
  title={Efficient Finite Initialization with Partial Norms for Tensorized Neural Networks and Tensor Networks Algorithms},
  author={Mata Ali, Alejandro and Perez Delgado, I\~nigo and Ristol Roura, Marina and Moreno Fdez. de Leceta, Aitor},
  journal={arXiv preprint arXiv:2309.06577},
  year={2023},
  eprint={2309.06577},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2309.06577}
}
```

## License

Source code in this repository is released under the [MIT License](LICENSE).

The preprint PDF (`Efficient_Finite_Initialization_for_Tensorized_Neural_Networks.pdf`) and the files under `figures/` are paper materials for [arXiv:2309.06577](https://arxiv.org/abs/2309.06577); they are **not** licensed under MIT. See [`NOTICE`](NOTICE) for that distinction and for third-party dependency notices.

## Contact

For questions or collaborations, contact:
**Alejandro Mata Ali**
`alejandro.mata.ali@gmail.com`