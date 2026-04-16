for resize in 896
do
  echo "Testing with resize = ${resize}"
  CUDA_VISIBLE_DEVICES=4 python eval.py \
    --model_name "UNI2" \
    --resize ${resize} \
    --dataroot "../PathoOptim/prostate-cancer-grade-assessment" \
    --train_name "train" \
    --test_name "test" \
    --seed 21 \
    --prune \
    --prune_layer 3 \
    --prune_ratio 0.6 \
    --use_cls_attn \
    --visualize
done