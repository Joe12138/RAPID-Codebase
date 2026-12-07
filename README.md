# RAPID

**Route-Conditioned Diffusion for Controllable Motion Generation** · AAAI 2027

RAPID generates joint vehicle trajectories conditioned on map routes. It models motion in a compact Frenet latent space and initializes diffusion with adaptive longitudinal and lateral motion prototypes aligned with each route.

## Installation

```bash
python -m pip install -e .
```

## Generate route prototypes

The core package can generate route prototypes with PyTorch and NumPy. By default, it combines seven longitudinal profiles with nine lateral offsets to produce 63 candidates per agent.

```python
import torch
from rapid.prototypes import FrenetPrototypePrior

prototypes = FrenetPrototypePrior()(
    speed=torch.tensor([8.0]),
    lateral_offset=torch.tensor([0.0]),
    max_speed=torch.tensor([15.0]),
    remaining_distance=torch.tensor([100.0]),
)
print(prototypes.values.shape)  # [1, 63, 60, 2]
print(prototypes.valid.shape)   # [1, 63]
```

Each point stores `(delta_s, d)` in meters. Positive `d` points to the left of the route. The validity mask marks candidates whose progress fits the remaining route length.

## Train the diffusion model

The training extra installs the bundled Frenet runtime and its Python dependencies. Install PyTorch and matching `torch-cluster` and `torch-scatter` builds for your platform using the [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/2.6.1/install/installation.html).

```bash
python -m pip install -e '.[training]'
rapid-train --help
```

Supply a QCNet checkpoint, matching Frenet basis and normalization arrays, and the baked multi-agent AV2 graph directories for training and validation.

```bash
rapid-train \
  --dataset-root /path/to/av2 \
  --train-processed-dir /path/to/baked-train \
  --val-processed-dir /path/to/baked-val \
  --qcnet-checkpoint /path/to/qcnet-av2.ckpt \
  --pca-dir /path/to/frenet-arrays \
  --accelerator gpu --devices 1
```

The default setup uses 50 observed steps, 60 future steps, and the 10-dimensional Frenet basis. For basis dimension `D`, the array directory must contain `s_mean_D.npy`, `VT_k_D.npy`, `V_k_D.npy`, `latent_mean_D.npy`, and `latent_std_D.npy`. Use the same arrays for training and inference. If providing raw AV2 splits, also supply their multi-agent route-sample pickles with `--train-route-samples-pkl` and `--val-route-samples-pkl` so the backend can bake the graphs.

Runs write TensorBoard logs, the resolved training arguments, and Lightning checkpoints under `--output-dir`. Pass `--resume` to resume a training checkpoint.

## Inference

```python
from rapid.inference import load_baked_scene, load_checkpoint, sample_futures

model = load_checkpoint(
    "/path/to/rapid.ckpt",
    qcnet_checkpoint="/path/to/qcnet-av2.ckpt",
    pca_dir="/path/to/frenet-arrays",
    device="cuda",
)
scene = load_baked_scene("/path/to/baked-scene.pkl")
samples = sample_futures(model, scene, num_samples=6)
print(samples.world_xy.shape)  # [eligible agents, samples, future steps, 2]
```

`samples.agent_indices` maps rows back to the input agents. The sample dimension is shared across agents in each scene. Use compatible baked inputs and trusted pickle and checkpoint files. For a pre-built PyG batch, pass it directly to `sample_futures`.

## Repository layout

| File | Role |
| --- | --- |
| `src/rapid/prototypes.py` | Standalone batched Frenet prototype generation |
| `src/rapid/frenet.py` | Projection, displacement conversion, and decoding |
| `src/rapid/route_encoder.py` | Masked route-sequence encoder |
| `src/rapid/route_batch.py` | Baked route tensor access for PyG batches |
| `src/rapid/sampling.py` | Unguided OPD DDPM and DDIM updates |
| `src/rapid/train.py` | RAPID training and checkpointing |
| `src/rapid/inference.py` | Baked scene loading, checkpoint loading and joint sampling |
| `src/rapid/_runtime/` | Bundled denoiser, QCNet backbone, AV2 data loader and training validation |

Existing local integrations can select a legacy Frenet checkout with `--backend-root` or `RAPID_BACKEND_ROOT`. The default uses the bundled implementation.

## License and acknowledgments

RAPID contributions are available under the [Apache License 2.0](LICENSE). The bundled Frenet runtime draws on [OptTrajDiff](https://github.com/YixiaoWang7/OptTrajDiff) for optimal-prior diffusion and [QCNet](https://github.com/ZikangZhou/QCNet) for scene encoding and forecasting. Adapted source files retain the applicable upstream copyright and license notices. The [upstream Apache-2.0 license text](LICENSES/Apache-2.0.txt) accompanies those files.

## Citation

If you find RAPID helpful, please star this repository and cite our AAAI 2027 paper. We will update the BibTeX entry with the final proceedings details.

### RAPID

```bibtex
@inproceedings{rapid2027,
  title     = {{RAPID: Route-Conditioned Diffusion for Controllable Motion Generation}},
  author    = {Lan, Wenxing and Zhang, Qingquan and Liu, Jialin and
               Yuan, Bo and Chen, Huanhuan and Yao, Xin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

### Upstream work

Please also consider citing OptTrajDiff and Query-Centric Trajectory Prediction.

```bibtex
@inproceedings{wang2025optimizing,
  title        = {Optimizing diffusion models for joint trajectory prediction and controllable generation},
  author       = {Wang, Yixiao and Tang, Chen and Sun, Lingfeng and Rossi, Simone and
                  Xie, Yichen and Peng, Chensheng and Hannagan, Thomas and Sabatini, Stefano and
                  Poerio, Nicola and Tomizuka, Masayoshi and others},
  booktitle    = {European Conference on Computer Vision},
  pages        = {324--341},
  year         = {2025},
  organization = {Springer}
}

@inproceedings{zhou2023query,
  title     = {Query-Centric Trajectory Prediction},
  author    = {Zhou, Zikang and Wang, Jianping and Li, Yung-Hui and Huang, Yu-Kai},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2023}
}
```
