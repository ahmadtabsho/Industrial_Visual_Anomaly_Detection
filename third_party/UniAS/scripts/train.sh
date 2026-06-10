python -m torch.distributed.launch --master_port=29501 --nproc_per_node=1 train_val.py \
#  --config ./configs/VisA_config.yaml \
#  --exp-path ./experiments/VisA
python -m torch.distributed.launch --master_port=29501 --nproc_per_node=1 train_val.py \
  --config ./configs/mvtec_ad_config.yaml \
  --exp-path ./experiments/mvtec_ad