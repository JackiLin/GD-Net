import argparse
import math
import os
import random
import shutil
import time
import warnings
import numpy as np

import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import torchvision.models as models

import pcl.loader
import pcl.builder

import scanpy as sc
import pandas as pd


model_names = sorted(name for name in models.__dict__
                     if name.islower() and not name.startswith("__")
                     and callable(models.__dict__[name]))

parser = argparse.ArgumentParser(description='GDNET Training')

# 1.input h5ad data
parser.add_argument('--input_csv_path', type=str, default="",
                    help='输入的CSV文件路径')

parser.add_argument('--obs_label_colname', type=str, default=None,
                    help='column name of the label in obs')

# parser.add_argument('--input_edge_path', type=str, default="", help='path to input edge index_csv file')
# 2.hyper-parameters
parser.add_argument('-j', '--workers', default=0, type=int, metavar='N',
                    help='number of data loading workers (default: 32)')

parser.add_argument('--epochs', default=100, type=int, metavar='N',
                    help='number of total epochs to run')

parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')

parser.add_argument('-b', '--batch_size', default=512, type=int,
                    metavar='N',
                    help='mini-batch size (default: 256), this is the total '
                         'batch size of all GPUs on the current node when '
                         'using Data Parallel or Distributed Data Parallel')

parser.add_argument('--lr', '--learning_rate', default=5e-3, type=float,
                    metavar='LR', help='initial learning rate', dest='lr')

parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum of SGD solver')

parser.add_argument('--wd', '--weight_decay', default=1e-6, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')

parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')

parser.add_argument('--schedule', default=[100, 120], nargs='*', type=int,
                    help='learning rate schedule (when to drop lr by 10x), if use cos, then it will not be activated')

parser.add_argument('--low_dim', default=128, type=int,
                    help='feature dimension (default: 128)')
parser.add_argument('--pcl_r', default=1024, type=int,
                    help='queue size; number of negative pairs; needs to be smaller than num_cluster (default: 16384)')
parser.add_argument('--moco_m', default=0.999, type=float,
                    help='moco momentum of updating key encoder (default: 0.999)')

parser.add_argument('--temperature', default=0.2, type=float,
                    help='softmax temperature')

parser.add_argument('--cos', action='store_true',
                    help='use cosine lr schedule')

parser.add_argument('--warmup_epoch', default=5, type=int,
                    help='number of warm-up epochs to only train with InfoNCE loss')

# augmentation prob
parser.add_argument("--aug_prob", type=float, default=0.5,
                    help="The prob of doing augmentation")

# random
parser.add_argument('--seed', default=0, type=int,
                    help='seed for initializing training. ')

# gpu
parser.add_argument('--gpu', default=0, type=int,  # None
                    help='GPU id to use.')

# logs and savings
parser.add_argument('-e', '--eval_freq', default=10, type=int,
                    metavar='N', help='Save frequency (default: 10)',
                    dest='eval_freq')

# parser.add_argument('-l', '--log_freq', default=5, type=int,
#                     metavar='N', help='print frequency (default: 10)')

parser.add_argument('--omics', default='geneExp,methylation,miRNAExp', type=str,
                    help='使用的组学，逗号分割')
# CJY metric
parser.add_argument('--save_dir', default='./result', type=str,
                    help='result saving directory')


def main():
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')

    if args.gpu is not None:
        warnings.warn('You have chosen a specific GPU. This will completely '
                      'disable data parallelism.')

    main_worker(args)



def main_worker(args):
    print(args)
    torch.cuda.set_per_process_memory_fraction(0.5, device=args.gpu)
    # 1. Build Dataloader

    gene = pd.read_csv(args.input_csv_path)
    omics = args.omics.split(",")
    omics_list = ['time','status'] + omics

    gene = gene[gene['GeneSymbol'].str.contains('|'.join(omics_list))]
    gene.set_index("GeneSymbol",drop=True,inplace=True)
    # gene.drop("GeneSymbol",axis=1,inplace=True)
    processed_adata = sc.AnnData(X=gene[2:].T.values)
    
    obs_label_colname = args.obs_label_colname
    gene_data = gene.iloc[2:].index.to_list()
    import networkx as nx
    pathway_file = "gene_relationship_ke.csv"
    pathway_df = pd.read_csv(pathway_file, header=None)
    pathway_data = pathway_df.values.tolist()
    gene_id_map = {gene: idx for idx, gene in enumerate(gene_data)}
    G = nx.Graph()

    for suf in omics:
        if suf=="miRNAExp":
            continue
        for pathway in pathway_data:
            source = pathway[0] + f"_{suf}"  # Source gene
            target = pathway[1] + f"_{suf}"  # Target gene
            if source in gene_data and target in gene_data:
                G.add_edge(gene_id_map[source], gene_id_map[target])
    G.add_edge(0, 0)
    edge_index = torch.tensor(list(G.edges())).t().contiguous().to(args.gpu)

    # find dataset name
    pre_path, filename = os.path.split(args.input_csv_path)
    dataset_name, ext = os.path.splitext(filename)
    # for batch effect dataset3
    if dataset_name == "counts":
        dataset_name = pre_path.split("/")[-1]
    if dataset_name == "":
        dataset_name = "unknown"

    # Define Transformation
    args_transformation = {
        # crop
        # without resize, it's better to remove crop

        # mask
        'mask_percentage': 0.2,
        'apply_mask_prob': args.aug_prob,

        # (Add) gaussian noise
        'noise_percentage': 0.8,
        'sigma': 0.2,
        'apply_noise_prob': args.aug_prob,

        # inner swap
        'swap_percentage': 0.1,
        'apply_swap_prob': args.aug_prob,

        # cross over with 1
        'cross_percentage': 0.25,
        'apply_cross_prob': args.aug_prob,

        # cross over with many
        'change_percentage': 0.25,
        'apply_mutation_prob': args.aug_prob
    }

    train_dataset = pcl.loader.scRNAMatrixInstance(
        adata=processed_adata,
        obs_label_colname=obs_label_colname,
        transform=True,
        args_transformation=args_transformation
    )
    eval_dataset = pcl.loader.scRNAMatrixInstance(
        adata=processed_adata,
        obs_label_colname=obs_label_colname,
        transform=False
    )
    args.pcl_r = args.batch_size * 4
    if args.batch_size > train_dataset.num_cells:
        args.batch_size = train_dataset.num_cells
        args.pcl_r = train_dataset.num_cells *4

    train_sampler = None
    eval_sampler = None
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None),
        num_workers=args.workers, pin_memory=True, sampler=train_sampler, drop_last=True)

    # dataloader for center-cropped images, use larger batch size to increase speed
    eval_loader = torch.utils.data.DataLoader(
        eval_dataset, batch_size=args.batch_size * 5, shuffle=False,
        sampler=eval_sampler, num_workers=args.workers, pin_memory=True)

    # 2. Create Model
    model = pcl.builder.MoCo(
        edge_index,
        pcl.builder.MLPEncoder,
        int(train_dataset.num_genes),
        args.low_dim, args.pcl_r, args.moco_m, args.temperature)
    print(model)

    if args.gpu is None:
        raise Exception("Should specify GPU id for training with --gpu".format(args.gpu))
    else:
        print("Use GPU: {} for training".format(args.gpu))

    cudnn.benchmark = True
    torch.cuda.set_device(args.gpu)
    model = model.cuda(args.gpu)

    # define loss function (criterion) and optimizer
    criterion = nn.CrossEntropyLoss()  # .cuda(args.gpu)

    optimizer = torch.optim.SGD(model.parameters(), args.lr,
                                momentum=args.momentum,
                                weight_decay=args.weight_decay)
    if not os.path.exists("finalFeat/{}".format(dataset_name)):
        os.makedirs("finalFeat/{}".format(dataset_name))
    # optionally resume from a checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            if args.gpu is None:
                checkpoint = torch.load(args.resume)
            else:
                # Map model to be loaded to specified single gpu.
                loc = 'cuda:{}'.format(args.gpu)
                checkpoint = torch.load(args.resume, map_location=loc)
            args.start_epoch = checkpoint['epoch']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            print("=> loaded checkpoint '{}' (epoch {})"
                  .format(args.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    # 2. Train Encoder
    # train the model
    start = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        adjust_learning_rate(optimizer, epoch, args)

        # train for one epoch
        train_unsupervised_metrics = train(train_loader, model, criterion, optimizer, epoch, args)

        # inference log & supervised metrics
        if epoch % args.eval_freq == 0 or epoch == args.epochs - 1:
            embeddings, gt_labels = inference(eval_loader, model) # (1542, 150)

            # 3. Final Savings
            # save feature & labels

            embeddings = pd.DataFrame(embeddings).T
            embeddings.columns = gene.columns
            embeddings = pd.concat([gene.iloc[:2,:],embeddings],axis=0,ignore_index=True)
            embeddings.insert(loc=0, column="GeneSymbol",
                        value=['time','status']+['a' + str(x) for x in range(0, int(args.low_dim))])
            embeddings.to_csv("finalFeat/{}/{}_fea.csv".format(dataset_name, "{}_{}_{}_{}".format(epoch, args.batch_size, args.lr, args.low_dim)), index=False)

    print(f"运行时长：{time.time()-start}秒")

def train(train_loader, model, criterion, optimizer, epoch, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    acc_inst = AverageMeter('Acc@Inst', ':6.2f')

    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, losses, acc_inst],
        prefix="Epoch: [{}]".format(epoch))

    # switch to train mode
    model.train()

    end = time.time()
    for i, (images, index, label) in enumerate(train_loader):
        # measure data loading time
        data_time.update(time.time() - end)

        # import pdb; pdb.set_trace()

        if args.gpu is not None:
            images[0] = images[0].cuda(args.gpu, non_blocking=True)
            images[1] = images[1].cuda(args.gpu, non_blocking=True)

        # compute output
        output, target, output_proto, target_proto = model(im_q=images[0], im_k=images[1],
                                                           index=index)

        # InfoNCE loss
        loss = criterion(output, target)

        losses.update(loss.item(), images[0].size(0))
        acc = accuracy(output, target)[0]
        acc_inst.update(acc[0], images[0].size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # measure elapsed time 
        batch_time.update(time.time() - end)
        end = time.time()

    progress.display(i + 1)

    unsupervised_metrics = {"accuracy": acc_inst.avg.item(), "loss": losses.avg}

    return unsupervised_metrics


def inference(eval_loader, model):
    model.eval()
    features = []
    labels = []

    for i, (images, index, label) in enumerate(eval_loader):
        images = images.cuda()
        with torch.no_grad():
            feat = model(images, is_eval=True)
        feat_pred = feat.data.cpu().numpy()
        label_true = label
        features.append(feat_pred)
        labels.append(label_true)

    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)

    return features, labels


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, 'model_best.pth.tar')


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


def adjust_learning_rate(optimizer, epoch, args):
    """Decay the learning rate based on schedule"""
    lr = args.lr
    if args.cos:  # cosine lr schedule
        lr *= 0.5 * (1. + math.cos(math.pi * epoch / args.epochs))
    else:
        # stepwise lr schedule
        for milestone in args.schedule:
            lr *= 0.1 if epoch >= milestone else 1.
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


if __name__ == '__main__':
    main()
