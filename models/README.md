# Models

The notebook uses two **public Kaggle resources** published by the RibonanzaNet authors. They are not stored in this repository:

| Folder | Content | Kaggle input name in the notebook |
|---|---|---|
| `models/ribonanzanet2d-final/` | RibonanzaNet source (`Network.py`, `dropout.py`, …) and `configs/pairwise.yaml` | `ribonanzanet2d-final` |
| `models/ribonanzanet-3d-finetune/` | fine-tuned 3D checkpoint `RibonanzaNet-3D.pt` | `ribonanzanet-3d-finetune` (notebook output) |

On Kaggle, simply attach both as notebook inputs. Locally, download them from Kaggle and place them as shown, or change the paths in `configs/inference.yaml`.
