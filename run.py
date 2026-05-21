import argparse
import os
import torch
import torch.backends
from exp.exp_pretrain import Exp_Pretrain
from exp.exp_forecast import Exp_Forecast
from utils.print_args import print_args
import random
import numpy as np
from comet_ml.integration.pytorch import log_model


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='TimesNet')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='linear_prob',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')
 
    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
    parser.add_argument('--pretrained_root', type=str, default='./checkpoints/', help='the root path saving pretrained model weight files')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%%)')

    # model define
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of Transformer model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=96,
                        help='the length of segmen-wise iteration of SegRNN')

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
 
    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', type=bool, default=False,
                        help='the controller of using dtw metric (dtw is time consuming, not suggested unless necessary)')

    # Augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--seed', type=int, default=2, help="Randomization seed")
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true",
                        help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true",
                        help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true",
                        help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true",
                        help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")

    # TimeXer
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')
    parser.add_argument('--patch_stride', type=int, default=16, help='stride between patch')

    # Pretrain
    parser.add_argument('--pretrain', default=False, action='store_true', help='Pretrain, self-supervised learning augmentation')
    parser.add_argument('--patch_loss', default=False, action='store_true', help='use patch loss to limit patch length')
    parser.add_argument('--hidden_dim', type=int, default=50, help='hidden dimension of the projector for each time step in a patch')
    parser.add_argument('--patch_min', default=6, type=int)
    parser.add_argument('--patch_max', default=32, type=int)
    parser.add_argument('--mask_mode', default='random', type=str)
    parser.add_argument('--few_shot', default=False)
    parser.add_argument('--pretrain_d_model', type=int, default=512, help='dimension of VQVAE model for pretraining')
    parser.add_argument('--pretrain_patience', type=int, default=10, help='pretrain early stopping patience')
    parser.add_argument('--pretrain_e_layers', type=int, default=2, help='num of encoder layers for pretraining') 
    parser.add_argument('--pretrain_d_ff', type=int, default=2048, help='dimension of fcn for pretraining') 
    parser.add_argument('--pretrain_n_heads', type=int, default=8, help='num of heads for pretraining')
    parser.add_argument('--C', type=int, default=4, help='compression ratio in VQVAE')
    parser.add_argument('--thresh', type=float, default=0.8, help='threshold for dynamic patching')
    parser.add_argument('--gumbel_tau', type=float, default=0.1, help='gumbel softmax temperature')
    parser.add_argument('--K', type=int, default=6, help='maximum number of patches')
    parser.add_argument('--S', type=int, default=11, help='number of patch slope categories')
    parser.add_argument('--w', type=float, default=5.0)
    parser.add_argument('--recon_revin', default=False, action='store_true', help='reconstruct the revin input')
 
    # for baseline PatchTST(supervised)
    parser.add_argument('--target_dim', type=int, default=7, help='target dimension')
    parser.add_argument('--attn_dropout', type=float, default=0, help='attention dropout')

    parser.add_argument('--block_hidden_size', type=int, default=128, help='hidden size of each block in VQVAE')
    parser.add_argument('--num_residual_layers', type=int, default=2, help='number of residual layers in VQVAE')
    parser.add_argument('--res_hidden_size', type=int, default=64, help='hidden size of residual layers in VQVAE')
    parser.add_argument('--embedding_dim', type=int, default=64, help='embedding dimension in VQVAE')
    parser.add_argument('--num_embeddings', type=int, default=256, help='number of embeddings in VQVAE')
    parser.add_argument('--commitment_cost', type=float, default=0.25, help='commitment cost in VQVAE')

    parser.add_argument('--pos_layers', type=int, default=0, help='number of position length generator layers')
    parser.add_argument('--pos_hid', type=int, default=128, help='hidden dimension of position length generator')
    parser.add_argument('--mustd_loss', default=False, action='store_true', help='use mustd loss for de-normalization')
    parser.add_argument('--loss_type', type=str, default='mse', help='loss type for reconstruction, L1 or L2')
    parser.add_argument('--freq_loss', default=False, action='store_true', help='use frequency domain loss')
    parser.add_argument('--use_comet', default=False, action='store_true', help='use comet ml to log experiments')

    args = parser.parse_args()

    fix_seed = args.seed
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)
    from datetime import datetime

    current_time = datetime.now()
    print("Current Time: ", current_time)

    if torch.cuda.is_available() and args.use_gpu:
        args.device = torch.device('cuda:{}'.format(args.gpu))
        print('Using GPU')
    else:
        if hasattr(torch.backends, "mps"):
            args.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        else:
            args.device = torch.device("cpu")
        print('Using cpu or mps')

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]
        print('Using multiple gpus: {}'.format(args.device_ids))

    print('Args in experiment:')
    print_args(args)

    Exp = Exp_Forecast if args.task_name == 'forecast' else Exp_Pretrain

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            patch_loss_setting = '_ploss' if args.patch_loss else ''
            setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_K{}_S{}_C{}_cb{}x{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_patience{}_{}{}_{}Mask_{}'.format(
                args.task_name,
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.K,
                args.S,
                args.C,
                args.num_embeddings,
                args.embedding_dim,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.expand,
                args.d_conv,
                args.factor,
                args.embed,
                args.distil,
                args.patience,
                args.des, patch_loss_setting, args.mask_mode, ii)
            pretrain_setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_K{}_S{}_w{}_cb{}x{}_rdim{}_rl{}_C{}_el{}_dff{}_thr{}_patience{}_{}{}_{}'.format(
                'pretrain',
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.seq_len,
                args.K,
                args.S,
                args.w,
                args.num_embeddings,
                args.embedding_dim,
                args.res_hidden_size,
                args.num_residual_layers,
                args.C,
                args.pretrain_e_layers,
                args.pretrain_d_ff,
                args.thresh,
                args.pretrain_patience,
                args.des, patch_loss_setting, ii)
            
            args.dataset_name = args.data_path.split('.')[0]
            pretrained_weight_path = os.path.join(args.pretrained_root, 'pretrain', args.model, args.dataset_name, args.model_id, pretrain_setting, 'checkpoint.pth')
            args.pretrained_weight_path = pretrained_weight_path

            exp = Exp(args)  # set experiments

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting, pretrained_weight_path)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            if args.use_comet:
                exp.comel_test(setting, test=0)
            else:
                exp.test(setting, test=0)
            if args.gpu_type == 'mps':
                torch.backends.mps.empty_cache()
            elif args.gpu_type == 'cuda':
                torch.cuda.empty_cache()
            if args.use_comet:
                # from exp.exp_forecast import experiment
                log_model(exp.experiment, model=exp.model, model_name="TheModel")
    else:
        exp = Exp(args)  # set experiments
        ii = 0
        patch_loss_setting = '_ploss' if args.patch_loss else ''
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_patience{}_{}{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.expand,
            args.d_conv,
            args.factor,
            args.embed,
            args.distil,
            args.patience,
            args.des, patch_loss_setting, ii)

        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        if args.gpu_type == 'mps':
            torch.backends.mps.empty_cache()
        elif args.gpu_type == 'cuda':
            torch.cuda.empty_cache()
