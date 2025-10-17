from tqdm import tqdm 
import numpy as np 
import torch 
from medpy import metric
import math
from copy import deepcopy
from einops import rearrange
from networks.propunet import ProPUNet
import torch.nn.functional as F
import nibabel as nib
from os.path import join as pjoin

def cal_metric(gt, pred):
    if pred.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        jacc = metric.binary.jc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        asd = metric.binary.asd(pred, gt)
        return np.array([dice, jacc, hd95, asd])
    else:
        return np.zeros(4)

def cal_lrecall_uf1(gt, pu, pred):
    if np.all(gt == pu):
        return np.asarray([0., 0.])

    l_pos_pred = pred[pu == 1]
    if (pu == 1).sum() > 0:
        l_recall = l_pos_pred.mean()
    else:
        l_recall = 1

    u_gt = gt[pu == 0]
    u_pred = pred[pu == 0]
    if u_pred.sum() > 0:
        u_f1 = metric.binary.dc(u_pred, u_gt)
    else:
        u_f1 = 0.
    return np.asarray([l_recall, u_f1])

def norm(image, bound=[-1000, 400]):
    image = (image - bound[0]) / (bound[1] - bound[0])
    image[image < 0.] = 0.
    image[image > 1.] = 1.
    return image

def run_2d_patches(net, inputs, patch_size=(128, 128), flip=True, flip_dims=[-2, -1]):
    bs, y, x = inputs.shape
    score_map = np.zeros_like(inputs).astype(np.float32)

    y_start, x_start = (y - patch_size[0]) // 2, (x - patch_size[1]) // 2
    crop_inputs = inputs[:, y_start : y_start + patch_size[0],
                            x_start : x_start + patch_size[1]]
    if flip:
        tmp_img4flip = deepcopy(crop_inputs)
        for f_dim in flip_dims:
            assert f_dim < 0, f"flip dimension must be presented in reversed order rather flip_dim = {f_dim}."
            crop_inputs = np.concatenate([crop_inputs, np.flip(tmp_img4flip, axis=f_dim)], axis=0)
    crop_inputs = torch.from_numpy(crop_inputs[:, np.newaxis].astype(np.float32)).cuda()
    with torch.no_grad():
        outs, *_ = net(crop_inputs)
        outs = torch.sigmoid(outs)
    outs = outs.cpu().data.numpy()[:, 0]    # -> num_flip*batch, d, h, w
    outs = rearrange(outs, "(bs f) h w -> bs f h w", bs=bs)
    # import pdb; pdb.set_trace()

    if flip:
        for idx, f_dim in enumerate(flip_dims):
            outs[:, idx+1] = np.flip(outs[:, idx+1], axis=f_dim)

    score_map[:, y_start : y_start + patch_size[0],
                 x_start : x_start + patch_size[1]] += outs.mean(1) # outs.sum(1)

    label_map = (score_map > 0.5).astype(np.uint8)
    return label_map

def run_patches(net, inputs, num_classes, patch_size=(32, 64, 64), flip=True, flip_dims=[-3, -2, -1], num_test_samples=1, is_binary=True):
    bs, z, y, x = inputs.shape
    score_map = np.zeros((bs, num_classes, z, y, x)).astype(np.float32)
    cnt = np.zeros((z, y, x)).astype(np.float32)

    def run(images):
        with torch.no_grad():
            if isinstance(net, ProPUNet):
                outs, *_ = net.sample_prior(images)
            else:
                outs, *_ = net(images)
            if is_binary:
                outs = torch.sigmoid(outs)
            else:
                outs = F.softmax(outs, dim=1)
        return outs.cpu().data.numpy()       # -> bs, n_cls, z, y, x
    
    z_start, y_start, x_start = (z-patch_size[0])//2, (y-patch_size[1])//2, (x-patch_size[2])//2
    crop_inputs = inputs[:, z_start : z_start + patch_size[0],
                            y_start : y_start + patch_size[1],
                            x_start : x_start + patch_size[2]]

    inputs = torch.from_numpy(crop_inputs[:, np.newaxis].astype(np.float32)).cuda()

    net.reset()
    for _ in range(num_test_samples):
        preds = run(inputs) # bs, c, ...
        score_map[:, :, z_start : z_start + patch_size[0],
                        y_start : y_start + patch_size[1],
                        x_start : x_start + patch_size[2]] += preds
        cnt[z_start:z_start+patch_size[0], y_start:y_start+patch_size[1], x_start:x_start+patch_size[2]] = \
            cnt[z_start:z_start+patch_size[0], y_start:y_start+patch_size[1], x_start:x_start+patch_size[2]] + 1

    if flip:
        for f_dim in flip_dims:
            net.reset()
            inputs = np.flip(crop_inputs.copy(), axis=f_dim)
            inputs = torch.from_numpy(inputs[:, np.newaxis].astype(np.float32)).cuda()
            for _ in range(num_test_samples):
                preds = run(inputs)
                preds = np.flip(preds, axis=f_dim)
                score_map[:, :, z_start : z_start + patch_size[0],
                                y_start : y_start + patch_size[1],
                                x_start : x_start + patch_size[2]] += preds
                cnt[z_start:z_start+patch_size[0], y_start:y_start+patch_size[1], x_start:x_start+patch_size[2]] = \
                    cnt[z_start:z_start+patch_size[0], y_start:y_start+patch_size[1], x_start:x_start+patch_size[2]] + 1
    
    cnt[cnt == 0] += 1e-6         # in case of div 0
    score_map = score_map / cnt[np.newaxis, np.newaxis, ...]
    if is_binary:
        label_map = (score_map.squeeze(1) > 0.5).astype(np.uint8)
    else:
        label_map = np.argmax(score_map, axis=1)
    return label_map

def pre_crop_3d(arr, crop_shape=(48, 96, 96)):
    z, y, x = arr.shape[-3], arr.shape[-2], arr.shape[-1]
    start_z = (z - crop_shape[0]) // 2
    start_y = (y - crop_shape[1]) // 2
    start_x = (x - crop_shape[2]) // 2
    if len(arr.shape) == 3:
        return arr[start_z:start_z+crop_shape[0], 
                   start_y:start_y+crop_shape[1], 
                   start_x:start_x+crop_shape[2]]
    elif len(arr.shape) == 4:
        return arr[:, start_z:start_z+crop_shape[0], 
                      start_y:start_y+crop_shape[1], 
                      start_x:start_x+crop_shape[2]]

def cal_lidc_metric(gt, pred):
    """
    Skip empty predictions that always are tiny objects;
    Those tiny objects should have little impact to final results.
    """

    dice = metric.binary.dc(pred, gt)
    jacc = metric.binary.jc(pred, gt)

    hd95, asd, count = 0, 0, 0
    for pd, lb in zip(pred, gt):
        if pd.sum() == 0:
            z, y, x = np.where(lb>0)
            center_z = (z[[0,-1]].sum() + 1)//2
            center_y = (y[[0,-1]].sum() + 1)//2
            center_x = (x[[0,-1]].sum() + 1)//2
            pd[center_z,center_y,center_x] = 1
        hd95 += metric.binary.hd95(pd, lb)
        asd += metric.binary.asd(pd, lb)
        count += 1
    hd95 /= (count + 1e-8)
    asd /= (count + 1e-8)
    return np.array([dice, jacc, hd95, asd])


def test_lidc(net, dataset, num_classes, test_batch=8, patch_size=(48, 96, 96), flip=False, flip_dims=[-2, -1], bound=[-1000, 400], 
              num_test_samples=1, is_binary=True, save_result=False, test_save_path=None):
    total_metrics = np.zeros(6)
    save_num = 20
    
    batch_image = []
    batch_label = []
    batch_pulbl = []
    count = 0
    idx = 0
    for data in tqdm(dataset):
        count += 1
        batch_image.append(pre_crop_3d(data["image"], crop_shape=(48, 96, 96)))
        batch_label.append(pre_crop_3d(data["gt_mask"], crop_shape=(48, 96, 96)))
        batch_pulbl.append(pre_crop_3d(data["train_mask"], crop_shape=(48, 96, 96)))
        if len(batch_image) == test_batch or count == len(dataset):
            batch_image = np.stack(batch_image, axis=0)
            batch_label = np.stack(batch_label, axis=0)
            batch_pulbl = np.stack(batch_pulbl, axis=0)
            batch_image = norm(batch_image, bound=bound)
            batch_preds = run_patches(net, batch_image, num_classes, patch_size=patch_size, flip=flip, flip_dims=flip_dims, num_test_samples=num_test_samples, is_binary=is_binary)
            if save_result and idx <= save_num:
                # for it_img, it_lab, it_prd in zip (batch_image, batch_label, batch_preds):
                it_img, it_lab, it_prd = batch_image[0], batch_label[0], batch_preds[0]
                assert test_save_path is not None 
                nib.save(nib.Nifti1Image(it_prd.astype(np.float32), np.eye(4)), pjoin(test_save_path, "%02d_pred.nii.gz" % idx))
                nib.save(nib.Nifti1Image(it_img.astype(np.float32), np.eye(4)), pjoin(test_save_path, "%02d_img.nii.gz" % idx))
                nib.save(nib.Nifti1Image(it_lab.astype(np.float32), np.eye(4)), pjoin(test_save_path, "%02d_gt.nii.gz" % idx))
                idx += 1
            metric1 = cal_lidc_metric(batch_label != 0, batch_preds != 0)
            metric2 = cal_lrecall_uf1(batch_label != 0, batch_pulbl != 0, batch_preds != 0)
            total_metrics[:4] += metric1
            total_metrics[4:] += metric2
            batch_image = []
            batch_label = []
            batch_pulbl = []
    return total_metrics / math.ceil(len(dataset)/test_batch)

def pre_crop(arr, crop_shape=(128, 128)):
    y, x = arr.shape[-2], arr.shape[-1]
    start_y = (y - crop_shape[0]) // 2
    start_x = (x - crop_shape[1]) // 2
    if len(arr.shape) == 3:
        return arr[:, start_y:start_y+crop_shape[0], start_x:start_x+crop_shape[1]]
    else:
        return arr[start_y:start_y+crop_shape[0], start_x:start_x+crop_shape[1]]


"""
https://github.com/HiLab-git/SSL4MIS/blob/master/code/val_3D.py
"""
def test_single_case(net, image, stride_xy, stride_z, patch_size, num_classes=1, num_test_samples=1, is_binary=True):
    w, h, d = image.shape

    # if the size of image is less than patch_size, then padding it
    add_pad = False
    if w < patch_size[0]:
        w_pad = patch_size[0]-w
        add_pad = True
    else:
        w_pad = 0
    if h < patch_size[1]:
        h_pad = patch_size[1]-h
        add_pad = True
    else:
        h_pad = 0
    if d < patch_size[2]:
        d_pad = patch_size[2]-d
        add_pad = True
    else:
        d_pad = 0
    wl_pad, wr_pad = w_pad//2, w_pad-w_pad//2
    hl_pad, hr_pad = h_pad//2, h_pad-h_pad//2
    dl_pad, dr_pad = d_pad//2, d_pad-d_pad//2
    if add_pad:
        image = np.pad(image, [(wl_pad, wr_pad), (hl_pad, hr_pad),
                               (dl_pad, dr_pad)], mode='constant', constant_values=0)
    ww, hh, dd = image.shape

    sx = math.ceil((ww - patch_size[0]) / stride_xy) + 1
    sy = math.ceil((hh - patch_size[1]) / stride_xy) + 1
    sz = math.ceil((dd - patch_size[2]) / stride_z) + 1
    # print("{}, {}, {}".format(sx, sy, sz))
    score_map = np.zeros((num_classes, ) + image.shape).astype(np.float32)
    cnt = np.zeros(image.shape).astype(np.float32)

    def run(images):
        with torch.no_grad():
            if isinstance(net, ProPUNet):
                outs, *_ = net.sample_prior(images)
            else:
                outs, *_ = net(images)
            if is_binary:
                outs = torch.sigmoid(outs)
            else:
                outs = F.softmax(outs, dim=1)
        return outs.cpu().data.numpy()       # -> bs, n_cls, z, y, x

    for x in range(0, sx):
        xs = min(stride_xy*x, ww-patch_size[0])
        for y in range(0, sy):
            ys = min(stride_xy * y, hh-patch_size[1])
            for z in range(0, sz):
                zs = min(stride_z * z, dd-patch_size[2])
                test_patch = image[xs:xs+patch_size[0],
                                   ys:ys+patch_size[1], zs:zs+patch_size[2]]
                test_patch = np.expand_dims(np.expand_dims(
                    test_patch, axis=0), axis=0).astype(np.float32)
                test_patch = torch.from_numpy(test_patch).cuda()

                with torch.no_grad():
                    net.reset()
                    for _ in range(num_test_samples):
                        y = run(test_patch)[0]
                        score_map[:, xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] \
                            = score_map[:, xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] + y
                        cnt[xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] \
                            = cnt[xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] + 1

    score_map = score_map/np.expand_dims(cnt, axis=0)
    if is_binary:
        assert num_classes == 1
        label_map = (score_map > 0.5).astype(np.uint8).squeeze(0)
    else:
        label_map = np.argmax(score_map, axis=0)

    if add_pad:
        label_map = label_map[   wl_pad:wl_pad+w, hl_pad:hl_pad+h, dl_pad:dl_pad+d]
        score_map = score_map[:, wl_pad:wl_pad+w, hl_pad:hl_pad+h, dl_pad:dl_pad+d]
    return label_map


def test_la(net, dataset, num_classes, patch_size=(96,96,96), stride_xy=16, stride_z=4, num_test_samples=1, is_binary=True, 
            save_result=False, test_save_path=None):
    total_metrics = np.zeros(6)
    idx = 0

    for sample in tqdm(dataset):
        image = sample["image"]
        label = sample["gt_mask"]
        pulbl = sample["train_mask"]
        prediction = test_single_case(
            net, image, stride_xy, stride_z, patch_size, num_classes=num_classes, num_test_samples=num_test_samples, is_binary=is_binary)
        # prediction = prediction[0]
        total_metrics[:4] += cal_metric(label != 0, prediction != 0)
        total_metrics[4:] += cal_lrecall_uf1(label != 0, pulbl != 0, prediction != 0)
        if save_result:
            nib.save(nib.Nifti1Image(prediction.astype(np.float32), np.eye(4)), pjoin(test_save_path,  "%02d_pred.nii.gz" % idx))
            nib.save(nib.Nifti1Image(image[:].astype(np.float32), np.eye(4)), pjoin(test_save_path, "%02d_img.nii.gz" % idx))
            nib.save(nib.Nifti1Image(label[:].astype(np.float32), np.eye(4)), pjoin(test_save_path, "%02d_gt.nii.gz" % idx))
        idx += 1
    return total_metrics / len(dataset)



def test_riga(net, dataloader, num_classes, num_test_samples=1, is_binary=True):
    total_metrics = np.zeros((2, 6))

    count = 0
    for data in tqdm(dataloader):
        batch_image = data["image"].cuda()
        batch_label = data["gt_mask"]
        batch_pulbl = data["train_mask"]
        
        batch_preds = torch.zeros(batch_label.size(0), num_classes, *batch_label.shape[2:], 
                                  dtype=batch_image.dtype, device=batch_image.device)

        with torch.no_grad():
            net.reset()
            for _ in range(num_test_samples):
                if isinstance(net, ProPUNet):
                    logits, *_ = net.sample_prior(batch_image)
                else:
                    logits, *_ = net(batch_image)
                if is_binary:
                    batch_preds += torch.sigmoid(logits)
                else:
                    batch_preds += F.softmax(logits, dim=1)

            # import pdb; pdb.set_trace()
            if is_binary:
                batch_preds = (batch_preds/num_test_samples > 0.5).cpu().data.numpy()
            else:
                batch_preds = torch.argmax(batch_preds/num_test_samples, dim=1).cpu().data.numpy()

        for prd, lbl, pul in zip(batch_preds, batch_label.data.numpy(), batch_pulbl.data.numpy()):
            count += 1
            if is_binary:
                metric1_disc = cal_metric(lbl.sum(0) > 0, prd.sum(0) > 0)    # cls-0 -> disc
                metric2_disc = cal_lrecall_uf1(lbl.sum(0) > 0, pul.sum(0) > 0, prd.sum(0) > 0) 
                metric1_cup = cal_metric(lbl[1], prd[1]) # cls-1 -> cup
                metric2_cup = cal_lrecall_uf1(lbl[1], pul[1], prd[1])
            else:
                metric1_disc = cal_metric(lbl.sum(0) > 0, prd > 0)    # cls-0 -> disc
                metric2_disc = cal_lrecall_uf1(lbl.sum(0) > 0, pul.sum(0) > 0, prd > 0) 
                metric1_cup = cal_metric(lbl[1], prd==2) # cls-1 -> cup
                metric2_cup = cal_lrecall_uf1(lbl[1], pul[1], prd==2)
            total_metrics[0, :4] += metric1_disc
            total_metrics[0, 4:] += metric2_disc
            total_metrics[1, :4] += metric1_cup
            total_metrics[1, 4:] += metric2_cup
    return total_metrics / count


# Test for Generalized Energy Distance 
# met = 1
def energy_distance(seg_samples, anno_masks, metric_func):
    num_annos = anno_masks.shape[0]
    num_segms = seg_samples.shape[0]

    d_matrix_YS = np.zeros(shape=(num_annos, num_segms), dtype=np.float32)
    d_matrix_YY = np.zeros(shape=(num_annos, num_annos), dtype=np.float32)
    d_matrix_SS = np.zeros(shape=(num_segms, num_segms), dtype=np.float32)

    # import pdb; pdb.set_trace()
    for idx in range(num_annos):
        ##########################################
        #   Calculate d(Y,S) = [1 - IoU(Y,S)],	 #
        #   with S ~ P_pred, Y ~ P_gt  			 #
        ##########################################
        # import pdb; pdb.set_trace()

        # iterate samples S
        for jdx in range(num_segms):
            try:
                met = metric_func(seg_samples[jdx], anno_masks[idx])
            except:
                met = 0
            d_matrix_YS[idx, jdx] = 1 - met

        ###########################################
        #   Calculate d(Y,Y') = [1 - IoU(Y,Y')],  #
        #   with Y,Y' ~ P_gt  	   				  #
        ###########################################
        # iterate the ground-truth modes Y' while exploiting the pair-wise symmetries for efficiency
        for jdx in range(idx, num_annos):
            met = metric_func(anno_masks[jdx], anno_masks[idx])
            d_matrix_YY[idx, jdx] = 1 - met
            d_matrix_YY[jdx, idx] = 1 - met

    #########################################
    #   Calculate d(S,S') = 1 - IoU(S,S'),  #
    #   with S,S' ~ P_pred        			#
    #########################################
    # iterate all samples S
    for idx in range(num_segms):
        # iterate all samples S'
        for jdx in range(idx, num_segms):
            try:
                met = metric_func(seg_samples[jdx], seg_samples[idx])
            except:
                met = 0.
            d_matrix_SS[idx, jdx] = 1. - met
            d_matrix_SS[jdx, idx] = 1. - met

    GED = 2 * d_matrix_YS.mean() - d_matrix_SS.mean() - d_matrix_YY.mean()
    return GED



def test_ged_lidc(net, dataset, num_test_samples, test_batch=8, patch_size=(48, 96, 96), bound=(-1000, 400)):
    total_ged = np.zeros(1)
    metric_func = metric.binary.jc
    batch_image = []
    batch_annos = []
    count = 0
    # import pdb; pdb.set_trace()
    for data in tqdm(dataset):
        count += 1
        batch_image.append(pre_crop_3d(data["image"], crop_shape=patch_size)) 
        batch_annos.append(pre_crop_3d(data["annos"].astype(np.uint8), crop_shape=patch_size))   
        if len(batch_image) == test_batch or count == len(dataset):
            net.reset()
            batch_preds = []

            batch_image = np.stack(batch_image, axis=0)
            batch_image = norm(batch_image, bound=bound)
            inputs = torch.from_numpy(batch_image[:, np.newaxis].astype(np.float32)).cuda()
            with torch.no_grad():
                for _ in range(num_test_samples):
                    outs, *_ = net.sample_prior(inputs)
                    outs = torch.sigmoid(outs)
                    batch_preds.append((outs > 0.5).cpu().data.numpy().astype(np.uint8))     
            
            batch_annos = np.stack(batch_annos, axis=1)     # -> NumAnno, bs, n_cls, ...
            batch_preds = np.stack(batch_preds, axis=0)     # -> NumPred, bs, ...

            ged = energy_distance(batch_preds[:,:,0], batch_annos, metric_func)
            total_ged += ged

            batch_image = []
            batch_annos = []

    return total_ged / math.ceil(len(dataset)/test_batch)


def test_ged_riga(net, dataloader, num_test_samples):
    total_metrics = np.zeros(2)
    metric_func = metric.binary.jc

    count = 0
    for data in tqdm(dataloader):
        batch_image = data["image"].cuda()
        batch_label = data["annos"].data.numpy().astype(np.uint8)  # -> bs, NumAnno, n_cls
        
        batch_preds = []
        with torch.no_grad():
            net.reset()
            for _ in range(num_test_samples):
                outs, *_ = net.sample_prior(batch_image)
                outs = torch.sigmoid(outs)
                batch_preds.append((outs > 0.5).cpu().data.numpy().astype(np.uint8))    
        
        batch_preds = np.stack(batch_preds, axis=1) # -> bs, NumPred, n_cls

        for prd, lbl in zip(batch_preds, batch_label):
            count += 1
            disc_ged = energy_distance(prd.sum(1)>0, lbl.sum(1)>0, metric_func)
            cup_ged = energy_distance(prd[:,1], lbl[:,1], metric_func)
            total_metrics += np.asarray([disc_ged, cup_ged])
    return total_metrics / count
                
    
