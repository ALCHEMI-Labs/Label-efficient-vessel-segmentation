# Label-efficient vessel segmentation of catheter-based angiograms with x0-prediction diffusion

Code and per-image results for the paper Label-efficient vessel segmentation of catheter-based angiograms with x0-prediction diffusion: a scaffold for expert annotation (Ranjan, Dev, Gonzalez; under review at JAMIA).

Segmentation models based on 6 architectures were trained on 16, 32, and 80 labeled images from the publicly available Dr-SAM dataset via 5×5-fold repeated cross-validation (25 times per architecture and label amount). x0-prediction diffusion model outperforms all other approaches at 16 labels; convolutional baselines catch up starting from 32 to 80.

## Contents of this repo

| File | Description |

|---|---|

| x0Diffusion.py | x0-prediction diffusion segmenter (proposed architecture) |

| eDiffusion.py | epsilon-prediction ablation, same architecture, MSE loss in noise space |

| Resnet.py | ResNet-50 UNet |

| DeeplabV3.py | DeepLabV3 with ResNet-50 backbone |

| ViT.py | ViT-B/16 backbone with DPT decoder |

| HybridResnetVit.py | Dual-path ResNet-50 and ViT-B/16 backbones with fusion head |

| sam.py | zero-shot SAM (ViT-B) with intensity-based point prompts inside Dr-SAM boxes |

| all_metrics_combined_long.csv | per-image test Dice and IoU for each model and data fraction, 52,500 rows |

| paper_stats.py | builds Table 2 and Table 3, as well as Supplementary Table S1 from the CSV |

## Dataset

[Dr-SAM dataset](https://github.com/vazgenzohranyan/Dr.SAM) (500 X-ray angiograms of the infrarenal aorta and iliac arteries with expert annotations and boxes) is not distributed in this repo; download it from its own repository and point the scripts at it.

## Dependencies

Python 3.10+ with torch, diffusers, segmentation-models-pytorch, timm, segment-anything, numpy, pandas, scipy; SAM requires sam_vit_b_01ec64.pth from the Segment Anything release.

Each model script is self-contained; set the path to the dataset and the data fraction at the top and run it, e.g., python x0Diffusion.py. Each run uses batch size 16, 50 epochs, Adam 1e-4, and the final epoch checkpoint; seeds are used for fixing 5-fold split and the train/validation split.

## Citation

A citation will be added when the paper is published. For now, please cite the repository.

## License

Apache-2.0. See LICENSE.
