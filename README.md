# GDNET

基于基因关系图的多组学对比学习：用 GCN + MoCo 把每个样本的基因表达压成低维特征。
本仓库是最小可运行版本，内置 demo 数据，克隆后可直接跑通训练。

## 环境

Python 3.8 + NVIDIA GPU（代码硬编码调用 CUDA，无 CPU 模式）。
已验证：Python 3.8.16 / torch 1.10.1+cu113 / torch-geometric 2.2.0 / scanpy 1.9.2。

安装依赖（顺序很重要，PyG 扩展需与 torch/CUDA 版本匹配）：

```bash
pip install torch==1.10.1+cu113 torchvision==0.11.2+cu113 \
    --extra-index-url https://download.pytorch.org/whl/cu113
pip install torch-geometric==2.2.0
pip install torch-sparse==0.6.13 torch-scatter==2.0.9 \
    torch-cluster==1.6.0 torch-spline-conv==1.2.1 \
    -f https://data.pyg.org/whl/torch-1.10.0+cu113.html
pip install -r requirements.txt
```

## 数据格式

CSV 中**行是特征、列是样本**：第 1 列为 `GeneSymbol`；第 2、3 行分别是 `time`、
`status`；其余行格式为 `基因名_组学后缀`（支持 `geneExp` / `methylation` / `miRNAExp`）。
`gene_relationship_ke.csv` 是无表头的 `源基因,目标基因` 边列表，基因名不带后缀。

内置 `data/demo.csv`：40 个样本、92 个特征（40 geneExp + 40 methylation + 12 miRNAExp），
对应 134 条边。`demo` 仅用于验证流程，真实实验请替换为自己的数据。

## 开始训练

在项目根目录执行：

```bash
python GDNET.py --input_csv_path=data/demo.csv --epochs 2 -b 16 --lr 0.001 \
                --cos --low_dim 8 --omics geneExp,methylation,miRNAExp
```

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--input_csv_path` | `""` | 输入 CSV 路径（必填） |
| `--omics` | `geneExp,methylation,miRNAExp` | 使用的组学，逗号分隔 |
| `--epochs` | 100 | 训练轮数 |
| `-b` / `--batch_size` | 512 | 批大小，超过样本数会自动下调 |
| `--lr` | 5e-3 | 初始学习率 |
| `--low_dim` | 128 | 输出特征维度 |
| `--cos` | 关 | 余弦学习率衰减 |
| `--gpu` | 0 | GPU 编号 |
| `-e` / `--eval_freq` | 10 | 每隔多少轮保存一次特征 |

输出在 `finalFeat/<数据集名>/<epoch>_<batch>_<lr>_<dim>_fea.csv`，
行为 `time`、`status`、`a0 … a{low_dim-1}`，列为样本 ID。

English version: `README_en.md`.
