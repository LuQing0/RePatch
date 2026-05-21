model_name=RePatch
gpu_id=0
train_epochs=100
patience=5
dataset=weather
task_name=forecast
mask_mode=random
seq_len=96
pred_len=96
K=4
S=11
e_layers=3
d_ff=256
nheads=4
batch_size=16
learning_rate=1e-4
lradj=type1
pretrain_patience=100
pretrain_e_layers=1
pretrain_d_ff=64
num_embeddings=256
embedding_dim=64
C=4
d_model=$((seq_len / C * embedding_dim))
pretrain_d_model=$((seq_len / C * embedding_dim))
thresh=0.65
w=10


python -u run.py \
  --seed 2021 \
  --lradj type1 \
  --loss_type smoothl1 \
  --task_name $task_name \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id weather_$seq_len'_'$seq_len \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len $seq_len \
  --label_len 0 \
  --pred_len $pred_len \
  --K $K \
  --S $S \
  --w $w \
  --learning_rate $learning_rate \
  --e_layers $e_layers \
  --d_model $d_model \
  --d_ff $d_ff \
  --d_layers 1 \
  --factor 3 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des 'Exp' \
  --n_heads $nheads \
  --batch_size $batch_size \
  --itr 1 \
  --train_epochs $train_epochs \
  --patience $patience \
  --mask_mode $mask_mode \
  --pretrain_e_layers $pretrain_e_layers \
  --pretrain_d_model $pretrain_d_model \
  --pretrain_d_ff $pretrain_d_ff \
  --pretrain_patience $pretrain_patience \
  --block_hidden_size 128 \
  --num_residual_layers 2 \
  --res_hidden_size 64 \
  --embedding_dim $embedding_dim \
  --num_embeddings $num_embeddings \
  --commitment_cost 0.25 \
  --thresh $thresh \
  --gpu $gpu_id

