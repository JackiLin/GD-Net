# GDNET

Graph-based multi-omics contrastive learning (GCN + MoCo) that compresses each
sample into low-dimensional features. This is a minimal runnable repo with a
built-in demo dataset.

## Requirements

Python 3.8 and an NVIDIA GPU (CUDA is hardcoded; no CPU mode).
Verified with Python 3.8.16 / torch 1.10.1+cu113 / torch-geometric 2.2.0 / scanpy 1.9.2.

```bash
pip install torch==1.10.1+cu113 torchvision==0.11.2+cu113 \
    --extra-index-url https://download.pytorch.org/whl/cu113
pip install torch-geometric==2.2.0
pip install torch-sparse==0.6.13 torch-scatter==2.0.9 \
    torch-cluster==1.6.0 torch-spline-conv==1.2.1 \
    -f https://data.pyg.org/whl/torch-1.10.0+cu113.html
pip install -r requirements.txt
```

## Data format

CSV with **features as rows, samples as columns**. Column 1 is `GeneSymbol`;
rows 2 and 3 are `time` and `status`; remaining rows are `<gene>_<omics>`
(`geneExp`, `methylation`, `miRNAExp`). `gene_relationship_ke.csv` is a headerless
`source,target` edge list of bare gene names.

Bundled `data/demo.csv`: 40 samples, 92 features, 134 edges — enough to verify
the pipeline end to end. Replace it with your own data for real experiments.

## Quick start

Run from the repository root:

```bash
python GDNET.py --input_csv_path=data/demo.csv --epochs 2 -b 16 --lr 0.001 \
                --cos --low_dim 8 --omics geneExp,methylation,miRNAExp
```

Key arguments:

| Argument | Default | Notes |
|---|---|---|
| `--input_csv_path` | `""` | Required input CSV path |
| `--omics` | `geneExp,methylation,miRNAExp` | Comma-separated omics |
| `--epochs` | 100 | Training epochs |
| `-b` | 512 | Batch size; auto-reduced if larger than sample count |
| `--lr` | 5e-3 | Initial learning rate |
| `--low_dim` | 128 | Output feature dimension |
| `--cos` | off | Cosine LR schedule |
| `--gpu` | 0 | GPU index |
| `-e` | 10 | Save features every N epochs |

Output: `finalFeat/<dataset>/<epoch>_<batch>_<lr>_<dim>_fea.csv`, with rows
`time`, `status`, `a0 ... a{dim-1}` and sample IDs as columns.

中文文档: `README.md`.
