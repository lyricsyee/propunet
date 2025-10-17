
dataset=LIDC
datadir=./data/LIDC

python ./code/train_vem.py --dataset_name $dataset --root_path $datadir --exp vem --model pu_unet_3D --total_steps 30 --iters_per_step 3200 --batch_size 16 \
                           --base_lr 0.001 --gpu 0 --use_consensus 1 --is_erode_mask 0 --erode_prop 0.1 --valid_prop 0.1 --early_stop_patience 30