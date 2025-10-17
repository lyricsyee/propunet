import argparse
import logging
import os, math
import random
import shutil
import sys
import time
import datetime

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader, SubsetRandomSampler
from tqdm import tqdm
import imgaug.augmenters as iaa
from itertools import cycle
from functools import partial

from networks.net_factory import net_factory
from dataloaders.riga_dataset import RIGADatasetPU, make_normalizer, make_data_aug
from dataloaders.lidc3d_dataset import LIDC3DDatasetPU, Generate3DSegNodules

from utils import loss_utils
from copy import deepcopy
from test_utils import test_lidc, test_riga, test_ged_lidc, test_ged_riga

from utils.train_utils import EarlyStopping

# for visualize
import matplotlib.pyplot as plt 
# import seaborn as sns
from einops import rearrange
import cv2
from medpy import metric

TEST = False

np.set_printoptions(precision=2, suppress=True)

parser = argparse.ArgumentParser()
parser.add_argument('--dataset_name', type=str, default="LIDC", help="dataset for experiments")
parser.add_argument('--root_path', type=str, default='../', help='Name of Experiment')
parser.add_argument('--exp', type=str, default='LIDC/', help='experiment_name')
parser.add_argument('--model', type=str, default='unet', help='model_name')

parser.add_argument('--total_steps', type=int, default=50, help='maximum epoch number to train')
parser.add_argument('--iters_per_step', type=int, default=300, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=2, help='batch_size per gpu')
parser.add_argument('--labeled_num', type=int, default=-1, help="number of labeled training data")
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.01, help='segmentation network learning rate')
parser.add_argument('--seed', type=int,  default=1337, help='random seed')
parser.add_argument('--gpu', type=str,  default='0', help='GPU to use')
parser.add_argument('--normalization', type=str,  default='batchnorm', help='')

parser.add_argument('--use_consensus', type=int, default=0, help='whether use consensus label (0 - False, 1 - True)')
parser.add_argument('--is_erode_mask', type=int, default=0, help='erode ground-truth mask (0 - False, 1 - True)')
parser.add_argument('--erode_prop', type=float, default=0.1, help='erode mask proportion')

parser.add_argument('--latent_encoder_depth', type=int, default=4, help='Depth of latent space encoder (4 by default)')
parser.add_argument('--inject_dim', type=int, default=6, help='prob-net injection dimension')
parser.add_argument('--kl_weight', type=float, default=1, help='elbo kl-term weight')

parser.add_argument('--test_samples', type=int, default=1, help='Num of samples from latent space')

parser.add_argument('--valid_prop', type=float, default=0.01, help='')
parser.add_argument('--early_stop_patience', type=int, default=20, help='')
parser.add_argument('--early_stop_step', type=int, default=10, help='')
parser.add_argument('--lidc_subset', type=int, default=0, help='')


args = parser.parse_args()

probnet_kwargs = dict(is_prob=True, inject_dim=args.inject_dim, lat_enc_depth=args.latent_encoder_depth)
net_kwargs = dict(lbs_head=False, num_1x1_conv=3, normalization=args.normalization)
net_kwargs.update(probnet_kwargs)

args.use_consensus = True if args.use_consensus == 1 else False
args.erode_mask = True if args.is_erode_mask == 1 else False
db_kwargs = dict(erode_mask=args.erode_mask, erode_prop=args.erode_prop)
if args.dataset_name in ["LIDC", "RIGA"]:
    db_kwargs.update(dict(consensus_label=args.use_consensus))

def worker_init_fn(worker_id):
    random.seed(args.seed + worker_id)

def update_ema_variables(model, ema_model, alpha, global_step):
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)

def sigmoid_rampup(current, rampup_length):
    """Exponential rampup from https://arxiv.org/abs/1610.02242"""
    if rampup_length == 0:
        return 1.0
    else:
        current = np.clip(current, 0.0, rampup_length)
        phase = 1.0 - current / rampup_length
        return float(np.exp(-5.0 * phase * phase))

def e_step(inf_net, inputs, pu_label):
    inf_net.reset()
    if pu_label.dim() != inputs.dim():
        pu_label.unsqueeze_(1)

    with torch.no_grad():
        post_logits, label_bias = [], []
        for _ in range(1):
            pt_lgts, lb_lgts = inf_net.sample_prior(inputs)
            post_logits.append(pt_lgts)
            label_bias.append(lb_lgts)
        post_logits = torch.stack(post_logits, dim=0).mean(0)
        label_bias = torch.stack(label_bias, dim=0).mean(0)
        unlabeled = 1. / (1. + post_logits.neg().exp() + (label_bias - post_logits).exp())
        py_condi_sx = torch.where(pu_label == 1, pu_label.float(), unlabeled)
    py_condi_sx.requires_grad_(requires_grad=False)
    return py_condi_sx

def main(args, snapshot_path):
    base_lr = args.base_lr
    root_path = args.root_path
    batch_size = args.batch_size
    total_steps = args.total_steps
    iters_per_step = args.iters_per_step

    
    if args.dataset_name == "RIGA":
        args.patch_size = (128, 128) #  
        args.num_classes = 2
        args.in_chns = 3
        args.feature_chns = 24
        args.db_csv_fn = "official_RIGA_PU_Dataset.csv"
        lr_base_step = 600 // batch_size
        testing_iters = 80         # roughly 40 iters per epoch

        train_augs = make_data_aug(phase='train')
        valid_augs = make_data_aug(phase='test')
        trans_kwargs = dict(reshaper=iaa.size.Resize(args.patch_size), normalization=make_normalizer("std"))
        db_kwargs.update(trans_kwargs)
        db_train = RIGADatasetPU(root_path, args.db_csv_fn, split="train", augmentations=train_augs, **db_kwargs)
        valid_num = round(args.valid_prop * len(db_train))
        db_valid = RIGADatasetPU(root_path, args.db_csv_fn, split="train", num_valid=valid_num, augmentations=valid_augs, **db_kwargs)
        dl_kwargs = dict(collate_fn=db_train.collate_fn)

        train_idx = list(range(valid_num, len(db_train)))
        trainsampler = SubsetRandomSampler(train_idx)
        trainloader = DataLoader(db_train, sampler=trainsampler, batch_size=batch_size, drop_last=True,
                                 num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn, **dl_kwargs)
        logging.info(f"Total num for train: {len(train_idx)}! ")
        logging.info(f"Total num for valid: {len(db_valid)}! ")

    elif args.dataset_name == "LIDC":
        args.patch_size = (32, 64, 64)
        args.num_classes = 1
        args.in_chns = 1
        args.feature_chns = 16
        lr_base_step = 640 // batch_size
        testing_iters = 80         # roughly 40 iters per epoch

        assert args.lidc_subset in [0, 1]
        if args.lidc_subset == 0:
            data_spts = "train"
        else:
            data_spts = ["train", "extra4train"]
        train_augs = Generate3DSegNodules(patch_size=args.patch_size, crop_method="random", bound=[-1000, 400])
        db_train = LIDC3DDatasetPU(root_path, split=data_spts, transforms=train_augs, **db_kwargs)
        db_valid = LIDC3DDatasetPU(root_path, split="valid", transforms=None, **db_kwargs)  

        if args.labeled_num < 0:
            train_idx = list(range(len(db_train)))
        else:
            assert args.labeled_num < len(db_train)
            train_idx = list(range(args.labeled_num))
        logging.info(f"Total num for train: {len(train_idx)}! ")
        logging.info(f"Total num for valid: {len(db_valid)}! ")

        trainsampler = SubsetRandomSampler(train_idx)
        trainloader = DataLoader(db_train, sampler=trainsampler, batch_size=batch_size, drop_last=True,
                                 num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
    else:
        raise NotImplementedError

    model = net_factory(backbone=args.model, mode="train", in_chns=args.in_chns, class_num=args.num_classes, 
                        patch_size=args.patch_size, feature_chns=args.feature_chns, **net_kwargs)
    model.train()

    if TEST:
        return 

    loss_criterion = loss_utils.ProPU_Loss(prop_alpha=1.)

    early_stopping = EarlyStopping(patience=args.early_stop_patience, verbose=False, delta=0, trace_func=logging.info, prefix="Train-epoch")
    early_stop_opt = EarlyStopping(patience=args.early_stop_step, verbose=False, delta=0, trace_func=logging.info, prefix="Train-iter")

    infer_net = deepcopy(model)
    for param in infer_net.parameters():
        param.detach_()
    infer_net.eval()

    writer = SummaryWriter(snapshot_path + '/log')

    epochs_per_step = iters_per_step // len(trainloader) + 1 
    logging.info("Train: {} steps, {} epochs and {} iters per step. {} iters per epoch. ".format(
        total_steps, epochs_per_step, iters_per_step, len(trainloader)))

    loss_tracing = {"total": 0, "recons": 0., "kl": 0., "posterior": 0., "label_bias": 0.}
    iter_num = 0
    oa_dice = 0
    oa_iter = 0
    tracing_count = testing_iters // 2

    start = time.time()
    for current_step in range(1, total_steps+1):
        since = time.time()
        if current_step > 1:
            ckpt = torch.load(os.path.join(snapshot_path, "iter_best.pth"))
            infer_net.load_state_dict(ckpt)
            model.load_state_dict(ckpt)
            for param in infer_net.parameters():
                param.detach_()
            infer_net.train(False)

        init_lr = base_lr * (np.linspace(1, 0.1, total_steps) ** 0.9)[current_step-1]
        optimizer = optim.Adam(model.parameters(), lr=init_lr, weight_decay=5e-5, betas=(0.1, 0.999))
    
        lr_step = 2 * lr_base_step
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda x: 0.98 ** (x//lr_step))
        early_stopping.reset()

        logging.info("~"*120)
        logging.info(f"Current step {current_step}: init_lr {init_lr}, lr_step {lr_step}. ")

        iter_num = 0
        step_best_dice = 0
        step_best_iter = 0

        iterator = tqdm(range(1, epochs_per_step+1), ncols=50)
        for epoch_num in iterator:
            for sampled_batch in trainloader:

                X, PU = sampled_batch["image"], sampled_batch["train_mask"]
                X, PU = X.cuda(), PU.cuda()

                py_condi_sx = e_step(infer_net, X, PU)
                post_logits, label_bias = model(X, pu_label=PU, exp_py=py_condi_sx)   # for prob
                
                elbo, rec, kl, postl, lbel = model.pu_elbo(post_logits, PU, label_bias, py_condi_sx, loss_criterion, beta=args.kl_weight)

                loss = elbo

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                model.reset() 

                iter_num += 1
                lr = optimizer.param_groups[0]["lr"]
                writer.add_scalar('OptInfo/lr', lr, iter_num)
                writer.add_scalar('OptInfo/total_loss', elbo, iter_num)
                writer.add_scalar('OptInfo/reconstruct', rec, iter_num)
                writer.add_scalar('OptInfo/kl_loss', kl, iter_num)
                writer.add_scalar('OptInfo/posterior', postl, iter_num)
                writer.add_scalar('OptInfo/label_bias', lbel, iter_num)

                loss_tracing["total"] += elbo.item()
                loss_tracing["recons"] += rec.item()
                loss_tracing["kl"] += kl.item()
                loss_tracing["posterior"] += postl.item()
                loss_tracing["label_bias"] += lbel.item()

                # if iter_num % tracing_count == 0:
                if iter_num % tracing_count == 0:
                    loss_tracing = {k:v/tracing_count for k, v in loss_tracing.items()}
                    logging.info("Iter-%d: loss %.4f, rec %.4f (post %.4f lb %.4f), kl %.6f | lr %.6f" % 
                                (iter_num, loss_tracing["total"], loss_tracing["recons"], loss_tracing["posterior"], 
                                loss_tracing["label_bias"], loss_tracing["kl"], lr))
                    loss_tracing = {k : 0. for k, _ in loss_tracing.items()}

                # visualize patches
                if iter_num % 1000 == 0:
                    def draw_conts(ax, msks, color, lw, ls):
                        cls_contours, _ = cv2.findContours((msks != 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        for _, cont_ in enumerate(cls_contours):
                            ax.plot(cont_[:, 0, 0], cont_[:, 0, 1], color=color, linewidth=lw, ls=ls)

                    Y = sampled_batch["gt_mask"]
                    bs = args.batch_size
                    Y = sampled_batch["gt_mask"]
                    imgs = X.cpu().data.numpy()[::bs//4]
                    trlb = PU.cpu().data.numpy()[::bs//4]
                    labs = Y.cpu().data.numpy()[::bs//4]
                    exps = py_condi_sx[::bs//4].cpu().data.numpy()
                    pred = post_logits.sigmoid()[::bs//4].cpu().data.numpy()
                    lbia = label_bias.sigmoid()[::bs//4].cpu().data.numpy()

                    imshow_args = dict()
                    if args.dataset_name == "LIDC":
                        avg_dices = [metric.binary.dc(pd[0], lb[0]) for pd, lb in zip(pred>0.5, labs)]
                        text = "Sample-1: {:.2f}    Sample-2: {:.2f}    Sample-3: {:.2f}    Sample-4: {:.2f}.".format(
                            avg_dices[0]*100, avg_dices[1]*100, avg_dices[2]*100, avg_dices[3]*100)

                        plt_imgs = rearrange(imgs[:, 0, 12:-12:2], "b d h w -> (b h) (d w)")      # 4, c, 4 ((32-24)/2) -> 
                        plt_trlb = rearrange(trlb[:,:,12:-12:2], "b c d h w -> c (b h) (d w)")
                        plt_labs = rearrange(labs[:,:,12:-12:2], "b c d h w -> c (b h) (d w)")
                        plt_exps = rearrange(exps[:,:,12:-12:2], "b c d h w -> c (b h) (d w)")
                        plt_pred = rearrange(pred[:,:,12:-12:2], "b c d h w -> c (b h) (d w)")
                        imshow_args = dict(cmap=plt.cm.gray)
                        figsize = (10, 10)
                        gt_color, pd_color, pu_color = ['red'], ['blue'], ['m']
                    elif args.dataset_name == "RIGA":
                        disc_dices = [metric.binary.dc(pd.sum(0)>0, lb.sum(0)>0) for pd, lb in zip(pred>0.5, labs)]
                        cup_dices = [metric.binary.dc(pd[1], lb[1]) for pd, lb in zip(pred>0.5, labs)]
                        avg_dices = np.asarray([disc_dices, cup_dices]).mean(0)
                        text = "Sample-1: {:.2f} ({:.2f} {:.2f})    Sample-2: {:.2f} ({:.2f} {:.2f})    ".format(
                            avg_dices[0]*100, disc_dices[0]*100, cup_dices[0]*100, 
                            avg_dices[1]*100, disc_dices[1]*100, cup_dices[1]*100)
                        text += "Sample-3: {:.2f} ({:.2f} {:.2f})   Sample-4: {:.2f} ({:.2f} {:.2f}).".format(
                            avg_dices[2]*100, disc_dices[2]*100, cup_dices[2]*100, 
                            avg_dices[3]*100, disc_dices[3]*100, cup_dices[3]*100)

                        plt_imgs = rearrange(imgs, "b c h w -> h (b w) c")
                        plt_trlb = rearrange(trlb, "b c h w -> c h (b w)")
                        plt_labs = rearrange(labs, "b c h w -> c h (b w)")
                        plt_exps = rearrange(exps, "b c h w -> c h (b w)")
                        plt_pred = rearrange(pred, "b c h w -> c h (b w)")
                        figsize = (16, 5)
                        gt_color, pd_color, pu_color = ['white', 'white'], ['blue', 'blue'], ['black', 'black']
                    else:
                        raise NotImplementedError

                    fig = plt.figure(figsize=figsize)
                    plt.imshow(plt_imgs, **imshow_args)
                    plt.imshow(plt_exps[0], vmin=0, vmax=1, alpha=0.666)
                    ax = fig.get_axes()[0]
                    
                    for idx in range(args.num_classes):
                        draw_conts(ax, plt_labs[idx], gt_color[idx], lw=2.0, ls='-')    # Ground-truth
                        draw_conts(ax, (plt_pred>0.5)[idx], pd_color[idx], lw=2.0, ls='--')   # Predictions
                        draw_conts(ax, (plt_exps>0.5)[idx], "cyan", lw=1.5, ls='-')    
                        draw_conts(ax, plt_trlb[idx], pu_color[idx], lw=1.5, ls=':')    # PU labels

                    ax.text(x=0.02, y=1.05, s=text, color="black", transform=ax.transAxes, ha="left", va="top", fontweight="bold", fontsize=13)
                    
                    ax.axis("off"); fig.tight_layout()
                    writer.add_figure("train/simi_fig", fig, iter_num)

                # valid 
                if iter_num % testing_iters == 0:
                    model.eval()
                    val_metrics = valid(args, model, db_valid, args.test_samples)
                    val_avg_metrics = val_metrics.mean(0) if len(val_metrics.shape) == 2 else val_metrics
            
                    if val_avg_metrics[0] > step_best_dice:
                        step_best_dice = val_avg_metrics[0]
                        step_best_iter = epoch_num
                        torch.save(model.state_dict(), os.path.join(snapshot_path, "iter_best.pth"))
                    
                    if val_avg_metrics[0] > oa_dice:
                        oa_dice = val_avg_metrics[0]
                        oa_iter = f"{current_step}/{epoch_num}"
                        torch.save(model.state_dict(), os.path.join(snapshot_path, "best_model.pth"))

                    if len(val_metrics.shape) == 1:
                        logging.info("Step %2d/Iter %4d: Val DC %.2f HD %.4f L_Rec %.2f U_F1 %.2f | It DC %.2f @%d | OA DC %.2f @%s. " % 
                                    (current_step, epoch_num, val_avg_metrics[0]*100, val_avg_metrics[2], val_avg_metrics[4]*100, val_avg_metrics[5]*100, 
                                    step_best_dice*100, step_best_iter, oa_dice*100, oa_iter))
                    else:
                        logging.info("It {:2d}/Ep {:4d}: Val lkh DC {:.2f} HD {:.4f} L_Rec {:.2f} U_F1 {:.2f} | It DC {:.2f} @{} | OA DC {:.2f} @{}. ".format(
                                        current_step, epoch_num, val_avg_metrics[0]*100, val_avg_metrics[2], val_avg_metrics[4]*100, val_avg_metrics[5]*100, 
                                        step_best_dice*100, step_best_iter, oa_dice*100, oa_iter))
                    model.train()
                    
                    early_stopping(val_avg_metrics[0])
                    if early_stopping.early_stop:
                        break

                if iter_num >= iters_per_step:
                    break
            if early_stopping.early_stop:
                iterator.close()
                break
            if iter_num >= iters_per_step:
                iterator.close()
                break

        writer.add_scalar("IterInfo/init_lr", init_lr, current_step)
        writer.add_scalar("IterInfo/best_dice", step_best_dice, current_step)

        time_consume = datetime.timedelta(seconds=time.time()-since)
        logging.info(f"~~~~~ Step {current_step} time consuming: {time_consume}  ~~~~~")
        del optimizer 
        del scheduler
        if early_stop_opt is not None:
            early_stop_opt(step_best_dice)
            if early_stop_opt.early_stop:
                break
    
    total = datetime.timedelta(seconds=time.time()-start)
    logging.info(f"~~~~~ Finalized, total time consuming: {total}  ~~~~~")
    writer.close()


def valid(args, model, dataset, test_num):
    if args.dataset_name == "LIDC":
        metrics = test_lidc(model, dataset, args.num_classes, test_batch=2, patch_size=args.patch_size, 
                            flip=True, flip_dims=[-3, -2, -1], bound=[-1000, 400], num_test_samples=test_num, is_binary=True)
    elif args.dataset_name == "RIGA":
        dloader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4, drop_last=False, pin_memory=True, 
                             worker_init_fn=worker_init_fn, collate_fn=dataset.collate_fn)
        metrics = test_riga(model, dloader, args.num_classes, num_test_samples=test_num, is_binary=True)
    else:
        raise NotImplementedError
    
    return metrics

def test(args, model, snapshot_path, sample_size=[1, 4, 8, 16]):
    test_save_path = os.path.join(snapshot_path, "predictions")
    if args.dataset_name in ["LIDC", "LA"] and not os.path.exists(test_save_path):
        os.makedirs(test_save_path)
    if args.dataset_name == "LIDC":
        db_test = LIDC3DDatasetPU(args.root_path, split="test", load_anno_masks=True, transforms=None, **db_kwargs) 
        test_kwargs = dict(test_batch=2, patch_size=args.patch_size, flip=True, flip_dims=[-3, -2, -1], bound=[-1000, 400])
        _test_fn = partial(test_lidc, **test_kwargs)
    elif args.dataset_name == "RIGA":
        test_augs = make_data_aug(phase='test')
        trans_kwargs = dict(reshaper=iaa.size.Resize(args.patch_size), normalization=make_normalizer("std"))
        db_kwargs.update(trans_kwargs)
        db_test = RIGADatasetPU(args.root_path, "official_RIGA_PU_Dataset.csv", split="test", load_anno_masks=True, augmentations=test_augs, **db_kwargs)
        db_test = DataLoader(db_test, batch_size=16, shuffle=False, num_workers=4, drop_last=False, pin_memory=True, 
                             worker_init_fn=worker_init_fn, collate_fn=db_test.collate_fn)
        _test_fn = test_riga
    else:
        raise NotImplementedError

    for test_n in [1, 4, 8, 16, 32]:
        if test_n == 32 and args.dataset_name == ["LIDC", "LA"]:
            metrics = _test_fn(model, db_test, args.num_classes, num_test_samples=test_n, is_binary=True, save_result=True, test_save_path=test_save_path)
        else:
            metrics = _test_fn(model, db_test, args.num_classes, num_test_samples=test_n, is_binary=True)
        if len(metrics.shape) == 1: 
            avg_metrics = metrics
            logging.info("TestNum=%d: dice %.2f jac %.2f hd95 %.4f asd %.4f rec_l %.2f f1_u %.2f. " % 
                        (test_n, avg_metrics[0]*100, avg_metrics[1]*100, avg_metrics[2], avg_metrics[3], avg_metrics[4]*100, avg_metrics[5]*100))
        else:
            avg_metrics = metrics.mean(0)
            logging.info("TestNum={}: dice {:.2f} {}, jac {:.2f} {}, hd95 {:.4f} {}, asd {:.4f} {}, rec_l {:.2f} {}, f1_u {:.2f} {}. ".format(test_n, 
                    avg_metrics[0]*100, metrics[:, 0]*100, 
                    avg_metrics[1]*100, metrics[:, 1]*100, 
                    avg_metrics[2], metrics[:, 2], 
                    avg_metrics[3], metrics[:, 3], 
                    avg_metrics[4]*100, metrics[:, 4]*100, 
                    avg_metrics[5]*100, metrics[:, 5]*100
                ))

    if args.dataset_name == "LIDC" or args.dataset_name == "RIGA":
        logging.info("Testing for generalized energy distance~")
        GEDs = []
        for size in sample_size:
            if args.dataset_name == "LIDC":
                ged = test_ged_lidc(model, db_test, size, patch_size=args.patch_size, test_batch=4)
            elif args.dataset_name == "RIGA":
                ged = test_ged_riga(model, db_test, size)
            else:
                raise NotImplementedError
            GEDs.append(ged)

        GEDs = np.asarray(GEDs)
        if len(GEDs.shape) == 1:
            avg_geds = GEDs
            logging.info("GEDs: S1=%.2f, S4=%.2f, S8=%.2f, S16=%.2f" % 
                        (avg_geds[0]*100, avg_geds[1]*100, avg_geds[2]*100, avg_geds[3]*100))
        else:
            avg_geds = GEDs.mean(-1)
            logging.info("GEDs: S1={:.2f} {}, S4={:.2f} {}, S8={:.2f} {}, S16={:.2f} {}".format(
                avg_geds[0]*100, GEDs[0]*100, avg_geds[1]*100, GEDs[1]*100, 
                avg_geds[2]*100, GEDs[2]*100, avg_geds[3]*100, GEDs[3]*100))


if __name__ == "__main__":
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    snapshot_path = "./model/{}/{}/{}".format(args.dataset_name, args.exp, args.model)
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    if not TEST:
        if os.path.exists(snapshot_path + '/code'):
            shutil.rmtree(snapshot_path + '/code')
        shutil.copytree('./code', snapshot_path + '/code', shutil.ignore_patterns(['.git', '__pycache__']))

    logging.basicConfig(filename=snapshot_path+"/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    main(args, snapshot_path)

    logging.info("overall best")
    model = net_factory(backbone=args.model, mode="test", in_chns=args.in_chns, class_num=args.num_classes, 
                        patch_size=args.patch_size, feature_chns=args.feature_chns,  **net_kwargs)
    ckpt = torch.load(os.path.join(snapshot_path, "best_model.pth"))
    model.load_state_dict(ckpt)
    model.eval()
    test(args, model, snapshot_path)
        
    
