# Pure-Delta Merging

Pure-Delta is a model merging method that applies spectral purification to each task vector before summation. The implementation builds on the checkpoint handling, dataset loaders, and evaluation framework of Iso-Merging. [Upstream Iso-Merging repository](https://github.com/danielm1405/iso-merging)

## How it works

For each task, subtract the shared pre-trained weights from the fine-tuned weights to obtain a task vector. For each eligible square weight matrix in that vector, compute its SVD, retain the leading `k` singular components, and set their singular values to a common constant. If `Uₖ` and `Vₖ` contain the retained singular vectors and `s` is the constant, the reconstructed update is `s · Uₖ Vₖᵀ`. Other tensors in the task vector pass through purification unchanged. Sum the purified task vectors and apply the result to the pre-trained model with scaling coefficient `α`.

| Setting | Default | Role |
| --- | --- | --- |
| `method.top_k_ratio` | `0.1` | Fraction of singular components to retain, rounded down with a minimum of one |
| `method.singular_value` | `0.8` | Common value assigned to the retained singular values |
| `method.auto_alpha_search` | `true` | Select `α` on the validation set using mean normalized accuracy |
| `method.manual_alpha` | `1.0` | Use this value of `α` when automatic search is disabled |

The implementation lives in [`src/utils/pure_delta.py`](src/utils/pure_delta.py). Hydra loads its defaults from [`config/method/pure_delta.yaml`](config/method/pure_delta.yaml).

## Installation

The Conda environment targets Linux with an NVIDIA GPU. Run the following commands from the repository root.

```bash
conda env create -f environment.yml
conda activate pure-delta
```

## Datasets

The eight-task benchmark uses Stanford Cars, DTD, EuroSAT, GTSRB, MNIST, RESISC45, SVHN, and SUN397. Set `PURE_DELTA_DATA_DIR` to an absolute path if you keep the data outside the repository. The examples below use the default location.

```bash
export PURE_DELTA_DATA_DIR="$PWD/datasets"
export PURE_DELTA_CHECKPOINT_DIR="$PWD/models/checkpoints"
mkdir -p "$PURE_DELTA_DATA_DIR" "$PURE_DELTA_CHECKPOINT_DIR"
```

The GTSRB, MNIST, and SVHN loaders try to download missing files automatically. The other five datasets need the layouts below. [Additional Task Vectors data instructions](https://github.com/mlfoundations/task_vectors/issues/1)

| Dataset | Data layout and preparation | Source |
| --- | --- | --- |
| Stanford Cars | Place `cars_train/`, `cars_test/`, `devkit/`, and `cars_test_annos_withlabels.mat` under `stanford_cars/`. | [Stanford Cars setup](https://github.com/mlfoundations/task_vectors/issues/1) |
| DTD | Extract the images to `dtd/images/<class>/`. Run `python split_dtd.py --root "$PURE_DELTA_DATA_DIR/dtd"` to create `dtd/train/` and `dtd/val/`. | [DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/) |
| EuroSAT | Extract the RGB images to `eurosat/<class>/`. Run `python split_eurosat.py --root "$PURE_DELTA_DATA_DIR/eurosat" --output "$PURE_DELTA_DATA_DIR/EuroSAT_splits"` to create `train/`, `val/`, and `test/` under the output directory. | [EuroSAT RGB](https://github.com/phelber/EuroSAT) |
| RESISC45 | Extract to `resisc45/<class>/`. Run `cp splits/resisc45/resisc45-*.txt "$PURE_DELTA_DATA_DIR/resisc45/"` to install the saved image lists. | [RESISC45 data setup](https://github.com/mlfoundations/task_vectors/issues/1) |
| SUN397 | Extract the original class hierarchy under `sun397/`. Run `python create_sun397_splits.py --root "$PURE_DELTA_DATA_DIR/sun397"` on a fresh extraction. The script rebuilds `sun397/train/` and `sun397/val/`. | [SUN397](https://vision.princeton.edu/projects/2010/SUN/) |

For DTD and SUN397, the evaluator selects `α` on a subset of the prepared `train/` folder and uses the prepared `val/` folder for final testing. EuroSAT uses its explicit `val/` and `test/` folders. RESISC45 draws a validation subset from its saved training list and uses its saved test list for final testing. The DTD, EuroSAT, and SUN397 split scripts depend on input file order. Reuse the prepared splits when comparing against an earlier run.

## Model checkpoints

Use the checkpoints linked by the upstream framework or equivalent weights from the same pre-trained backbone. Choose `ViT-B-16`, `ViT-B-32`, or `ViT-L-14`. [Task Singular Vectors weights](https://drive.google.com/drive/folders/1UEM1Thcz1c7dc1nji1i5uTN53Kf6G3-e?usp=sharing) · [Tall Masks weights](https://drive.google.com/drive/folders/15ParSng4d5xSdaWdBFsg1617zPXT8Dae)

Arrange the files under `PURE_DELTA_CHECKPOINT_DIR` as shown for a ViT-B-16 run with MNIST and Cars.

```text
ViT-B-16/
├── MNISTVal/
│   ├── nonlinear_zeroshot.pt
│   └── nonlinear_finetuned.pt
├── CarsVal/
│   └── nonlinear_finetuned.pt
└── head_MNISTVal.pt           # optional classification-head cache
```

Each selected dataset needs a `<Dataset>Val/nonlinear_finetuned.pt` file. The evaluator reads the shared `nonlinear_zeroshot.pt` from `MNISTVal/` even when the selected tasks exclude MNIST. OpenCLIP may download its pre-trained backbone when first initialized. Classification heads absent from the cache are built and saved under the model directory. The normalized score uses the per-task reference accuracies in `results/single_task/`. Use reference accuracies from the same checkpoint and data split when using your own weights.

## Run Pure-Delta

Once the MNIST checkpoints are in place, test the pipeline on one task with a fixed coefficient.

```bash
python main.py method=pure_delta model=ViT-B-16 'DATASETS=[MNIST]' \
  method.auto_alpha_search=false method.manual_alpha=0.1
```

Run all eight tasks with automatic coefficient selection on the validation set.

```bash
python main.py method=pure_delta model=ViT-B-16 num_tasks=8 \
  method.top_k_ratio=0.1 method.singular_value=0.8
```

Sweep the four singular-value settings used in the original ablation. Set `model` to each backbone to run all three. The default coefficient grid uses 31 points from 0 to 1, with the zero endpoint dropped for Pure-Delta.

```bash
model=ViT-B-16
for singular in 0.1 0.3 0.5 0.8; do
  python main.py method=pure_delta model="$model" num_tasks=8 \
    method.top_k_ratio=0.1 method.singular_value="$singular" \
    method.auto_alpha_search=true n_eval_points=31 early_stopping=false
done
```

The original runs set the common singular value directly in Python. This release records it in the Hydra configuration and includes it in the output path. Evaluation writes JSON summaries to `results/` and Hydra configurations and logs to `logs/`. Weights & Biases is disabled by default. Set `wandb.mode=offline` or `wandb.mode=online` to enable it.

## Run baselines

Use identical datasets and weights when comparing methods. The following commands use ViT-B-16 and eight tasks.

```bash
python main.py model=ViT-B-16 num_tasks=8 method=zeroshot
python main.py model=ViT-B-16 num_tasks=8 method=average
python main.py model=ViT-B-16 num_tasks=8 method=sum  # Task Arithmetic
python main.py model=ViT-B-16 num_tasks=8 method=ties
python main.py model=ViT-B-16 num_tasks=8 method=iso_c
python main.py model=ViT-B-16 num_tasks=8 method=iso_cts method.common_space_fraction=0.8
python main.py model=ViT-B-16 num_tasks=8 method=TSVM
python main.py model=ViT-B-16 num_tasks=8 method=consensus
python main.py model=ViT-B-16 num_tasks=8 method=tall_mask
python main.py model=ViT-B-16 num_tasks=8 method=mag_masking
```

## Acknowledgments and license

Pure-Delta contributes per-task spectral purification and summation within the Iso-Merging experiment framework. The upstream project accompanies *No Task Left Behind: Isotropic Model Merging with Common and Task-Specific Subspaces*, by Daniel Marczak, Simone Magistri, Sebastian Cygert, Bartłomiej Twardowski, Andrew D. Bagdanov, and Joost van de Weijer, ICML 2025. The original figure reproduction script is available as `plot_iso_merging_fig3a.py`. [Iso-Merging repository](https://github.com/danielm1405/iso-merging) · [Iso-Merging paper](https://arxiv.org/abs/2502.04959)

The upstream implementation also credits Task Singular Vectors and Tall Masks. This release preserves the Apache 2.0 license. [Task Singular Vectors](https://github.com/AntoAndGar/task_singular_vectors) · [Tall Masks](https://github.com/nik-dim/tall_masks) · [License](LICENSE)
