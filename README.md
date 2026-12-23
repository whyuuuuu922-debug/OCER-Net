# REDR-Net

PyTorch implementation of **REDR-Net: Observation-Guided Regional Encoding and Decision Refinement for Land-Cover Classification with Missing Modalities**.

```mermaid
graph LR
    A["Available HSI and auxiliary imagery"] --> B["Observation-Guided Regional Encoding"]
    B --> C["Shared Transformer"]
    C --> D["Class-Evidence Decision Refinement"]
    D --> E["Center-pixel classification"]
```

## Datasets

- **Houston2013** uses HSI, floating-point LiDAR elevation, and the official TR and VA labels. Follow the competition's data access instructions. [University of Houston](https://machinelearning.ee.uh.edu/2013-ieee-grss-data-fusion-contest/) · [IEEE GRSS](https://www.grss-ieee.org/community/technical-committees/2013-ieee-grss-data-fusion-contest/)
- **Trento** uses the HSI, LiDAR, and labels under `Trento/` in the EndNet archive. [Google Drive download](https://drive.google.com/file/d/1UaeUWqTHhXzpwGHZElcF8AHwmVo0IwaV/view?usp=sharing) · [EndNet](https://github.com/danfenghong/IEEE_GRSL_EndNet)
- **Augsburg** uses the HSI, SAR, and labels under `HS-SAR-DSM Augsburg/` in the S2FL archive. [Google Drive download](https://drive.google.com/file/d/1dLJJrNJpQoQeDHybs37iGxmrSU6aP2xv/view?usp=sharing) · [S2FL](https://github.com/danfenghong/ISPRS_S2FL)

## Usage

Use PyTorch 2.8.0 with CUDA for training and install the data dependencies.

```bash
python -m pip install "numpy>=2.0.2,<3" "scipy>=1.13.1,<2" "tifffile>=2024.8.30"
```

Prepare local copies of the downloaded datasets. Replace each source path with your extracted directory. Houston2013 requires the original floating-point elevation DSM.

```bash
python prepare_data.py --dataset Houston2013 --source "/path/to/Houston2013" --houston-dsm "/path/to/houston_lidar.mat" --data-root datasets
python prepare_data.py --dataset Trento --source "/path/to/Trento" --data-root datasets
python prepare_data.py --dataset Augsburg --source "/path/to/HS-SAR-DSM Augsburg" --data-root datasets
```

Run pretraining, teacher training, student training, and evaluation. The first command builds a training and test split from the local benchmark labels and records the run settings under `runs/`. Evaluation uses that run's held-out pixels in all three input states.

```bash
python pretrain.py --dataset Houston2013 --data-root datasets --output runs/pretraining --device cuda
python train.py --source runs/pretraining/Houston2013/source.pt --data-root datasets --output runs/trained --device cuda
python evaluate.py --checkpoint runs/trained/Houston2013/student.pt --data-root datasets --output-dir results --device cuda
```

For Trento or Augsburg, replace `Houston2013` in the commands. Reissue the same command to resume a run from its last saved checkpoint. Evaluation saves `metrics.json` and `predictions.npz` under the corresponding dataset directory in `results/`.

## Citation

If you use REDR-Net, cite the accompanying manuscript.

```bibtex
@misc{redrnet,
  title = {{REDR-Net}: Observation-Guided Regional Encoding and Decision Refinement for Land-Cover Classification with Missing Modalities},
  note = {Manuscript}
}
```

Upstream LDS²AE attribution is provided in [NOTICE](NOTICE).
