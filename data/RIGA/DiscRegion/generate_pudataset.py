import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np 
import pandas as pd 
import os, pickle, shutil
from glob import glob
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, roc_curve
from PIL import Image
# import cv2
# from einops import rearrange


# csv_file = './DiscRegion/Glaucoma_multirater_MESSIDOR.csv'

def csv_file_to_pu_dataset(csv_file):
    center = csv_file.split('_')[-1].split('.')[0]
    df = pd.read_csv(csv_file)
    caseid2raters = {}
    for idx, row in df.iterrows():
        img_name = row['imgName'].replace('\\', '/')
        mask_name = row['maskName'].replace('\\', '/')
        rater = int(row['rater'])
        
        # case_id = img_name.split('/')[-1][:-4]
        
        if img_name not in caseid2raters:
            caseid2raters[img_name] = [(rater, mask_name)]
        else:
            caseid2raters[img_name].append((rater, mask_name))
            
    pu_learning = []
    for img_name, items in caseid2raters.items():
        masks = []
        for item in items:
            rater, mask_name = item
            if rater == 0:
                gt_path = mask_name
                continue
            mask_image = Image.open(mask_name).convert('L')
            mask_arr = np.asarray(mask_image)
            mask_arr = mask_arr / 255.0 if (mask_arr > 0).any() else mask_arr
            # print(mask_arr.shape)
            masks.append(mask_arr)
            
        import pdb; pdb.set_trace()
        masks = np.stack(masks, axis=0)
        disc = masks.copy()
        disc = disc > 0.  # 0.5, 1.0
        disc = (disc.mean(0) == 1.).astype(np.uint8) # maximum
        cup = masks.copy()
        cup = cup == 1.   # 0.5, 1.0
        cup = (cup.mean(0) == 1.).astype(np.uint8)
        final_mask = np.stack((disc, cup), axis=0)
        
        # save_path = img_name.replace('Image/', 'PU/')
        dir_name = os.path.dirname(img_name).replace('Image/', 'PU/')
        if not os.path.exists(dir_name):
            os.makedirs(dir_name)
        filename = os.path.basename(img_name).split('.')[0]
        save_path = os.path.join(dir_name, '%s.npy' % filename)
        np.save(save_path, final_mask)
        line = [center + '@' + str(len(pu_learning) + 1).zfill(3), img_name, save_path, gt_path, '6']
        pu_learning.append(line)

    new_df = pd.DataFrame(pu_learning, columns=['data index', 'image path', 'pu path', 'gt path', 'consensus'])
    # new_df.to_csv(csv_file.replace('multirater', 'PULearning'), index=None)
    return new_df
    
if __name__ == '__main__':
    csv_file = glob('*multirater*.csv')
    csv_file.sort()
    dfs = []
    for each in csv_file:
        print(each)
        this_df = csv_file_to_pu_dataset(each)
        dfs.append(this_df)
    dfs = pd.concat(dfs)
    # dfs.to_csv('Glaucoma_PULearning_All.csv', index=None)
    
    # for idx, row in dfs.iterrows():
    #     new_line






