model_name=RePatch
gpu_id=0
train_epochs=100
patience=10
dataset=ETTh1
task_name=forecast
commitment_cost=0.75
mask_mode=random
seq_len=96
pred_len=96
patch_len=16
K=2
S=11
e_layers=4
d_ff=128
nheads=4
batch_size=16
learning_rate=5e-5
lradj=type1
embedding_dim=64
num_embeddings=256
pretrain_e_layers=2
C=4
d_model=$((seq_len / C * embedding_dim))
pretrain_patience=1000
pretrain_d_model=$((seq_len / C * embedding_dim))
pretrain_d_ff=64
pretrain_nheads=4
thresh=0.6
w=10
seed=2021


python -u run.py \
  --seed $seed \
  --lradj $lradj \
  --loss_type smoothl1 \
  --task_name $task_name \
  --is_training 1 \
  --root_path ../dataset/ETT/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_$seq_len'_'$seq_len \
  --model $model_name \
  --data ETTh1 \
  --features M \
  --seq_len $seq_len \
  --label_len 0 \
  --pred_len $pred_len \
  --patch_len $patch_len \
  --K $K \
  --S $S \
  --w $w \
  --e_layers $e_layers \
  --d_model $d_model \
  --d_ff $d_ff \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --n_heads $nheads \
  --itr 1 \
  --batch_size $batch_size \
  --learning_rate $learning_rate \
  --train_epochs $train_epochs \
  --patience $patience \
  --pretrain_e_layers $pretrain_e_layers \
  --pretrain_d_ff $pretrain_d_ff \
  --pretrain_n_heads $pretrain_nheads \
  --pretrain_d_model $pretrain_d_model \
  --pretrain_patience $pretrain_patience \
  --block_hidden_size 128 \
  --num_residual_layers 2 \
  --res_hidden_size 64 \
  --embedding_dim $embedding_dim \
  --num_embeddings $num_embeddings \
  --commitment_cost $commitment_cost \
  --C $C \
  --thresh $thresh \
  --gpu $gpu_id
