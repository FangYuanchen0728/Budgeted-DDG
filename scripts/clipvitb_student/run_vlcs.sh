gpu_id=$1
data=${2:-0}
path=${3:-"./data"}
lmd=${4:-0.5}
seed=${5:-0}

# 设置可见 GPU
export CUDA_VISIBLE_DEVICES=$gpu_id



backbone="ViT-L/14"
# backbone="ViT-B/16"
dataset_list=("OfficeHome" "PACS" "VLCS" "TerraIncognita" "DomainNet")
dataset=${dataset_list[$data]}

echo "CLIP backbone: "$backbone
echo "Dataset: "$dataset
echo "Using GPUs:" $CUDA_VISIBLE_DEVICES
echo "nproc_per_node:" $nproc_per_node

name="vitb-CLIP"
pretrain_pth="train_output/$dataset/vitb-stage1-swad-$backbone/checkpoints/"

CUDA_VISIBLE_DEVICES=$gpu_id python train_all.py $name \
    --clip_backbone $backbone \
    --stage1_steps 800 \
    --swadstart_steps 800 \
    --checkpoint_freq 100 \
    --steps 2400 \
    --lmd $lmd \
    --seed $seed \
    --model_save 5000 \
    --data_dir $path \
    --backbone "clip_vit-b16" \
    --algorithm DistillDiffusion \
    --dataset $dataset \
    --teacher_budget 1.0 \
    --dfc_image_target ddg \
    --swad True 


