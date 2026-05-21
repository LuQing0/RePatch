from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
from torch.nn.parallel import DistributedDataParallel
import os
import time
import warnings
import numpy as np
from datetime import datetime
from utils.dtw_metric import dtw, accelerated_dtw
from utils.augmentation import run_augmentation, run_augmentation_single
from utils.losses import patch_entropy_loss

warnings.filterwarnings('ignore')


def get_model(model):
    "Return the model maybe wrapped inside `model`."    
    return model.module if isinstance(model, (DistributedDataParallel, nn.DataParallel)) else model


class Exp_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Forecast, self).__init__(args)
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        if self.args.use_comet:
            from comet_ml import start
            from comet_ml.integration.pytorch import log_model
            experiment = start(
                api_key="",
                project_name="",
                workspace=""
            )
            experiment.set_name(f"{self.args.model}_sl{self.args.seq_len}_pl{self.args.pred_len}_el_{self.args.e_layers}_nh{self.args.n_heads}_dff{self.args.d_ff}[{self.args.model_id}_{self.args.num_embeddings}x{self.args.embedding_dim}_C{self.args.C}_el{self.args.pretrain_e_layers}_dff{self.args.pretrain_d_ff}thr{self.args.thresh}]_{run_id}")
            experiment.add_tag(self.args.task_name)
            experiment.log_parameters(vars(self.args))

            experiment.log_text("model_summary", str(self.model))
            print('Use Comet ML to log experiments')
            self.experiment = experiment
        else:
            print('Not using Comet ML')

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()
        print('=================== Model {} ==================='.format(self.args.model))
        print(model)
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        self.dataset = os.path.splitext(self.args.data_path)[0]
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self, type="mse"):
        # criterion = nn.MSELoss()
        if type == "mse":
            print('Using MSE loss function')
            criterion = nn.MSELoss()
        elif type == "smoothl1":
            print('Using SmoothL1 loss function')
            criterion = nn.SmoothL1Loss(beta=0.1)
        return criterion 

 
    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.model == 'RePatch':
                            # outputs, split_points, split_probs = self.model(batch_x)
                            outputs, patch_mask_ln = self.model(batch_x)
                        else:
                            outputs, mask, pretrain_label = self.model(batch_x)
                else:
                    if self.args.model == 'RePatch':
                        # outputs, split_points, split_probs = self.model(batch_x)
                        outputs, patch_mask_ln, y_meanstd = self.model(batch_x)
                    else:
                        outputs, mask, pretrain_label = self.model(batch_x)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]

                # self.mask = mask

                if self.args.mustd_loss:
                    ymeanstd = torch.permute(y_meanstd, (0, 2, 1))
                    ymean = ymeanstd[:, 0, :].unsqueeze(1)
                    ystd = ymeanstd[:, 1, :].unsqueeze(1)
                    _ = self.model.mustd_model.revin_in(batch_x, "norm")
                    norm_y = self.model.mustd_model.revin_out(batch_y, "norm")
                    loss_mu = criterion(
                        self.model.mustd_model.revin_out.mean - self.model.mustd_model.revin_in.mean, ymean
                    )
                    loss_std = criterion(
                        self.model.mustd_model.revin_out.stdev - self.model.mustd_model.revin_in.stdev, ystd
                    )
                    loss_decode = criterion(outputs, norm_y)
                    loss_all = criterion(
                        outputs * (ystd.detach() + self.model.mustd_model.revin_in.stdev)
                        + (ymean.detach() + self.model.mustd_model.revin_in.mean),
                        batch_y,
                    )

                    recon_loss = loss_all.detach().cpu()
                else:
                    pred = outputs.detach().cpu()
                    true = batch_y.detach().cpu()
                    recon_loss = criterion(pred, true)

                patch_loss = torch.zeros_like(recon_loss)
                recon_loss = recon_loss.cpu().numpy()
                patch_loss = patch_loss.cpu().numpy()
                loss = recon_loss + 0.7 * patch_loss
                total_loss.append(loss)

        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting, pretrained_weight_path):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')
        self.dataset_name = self.args.data_path.split('.')[0]


        folder_path = './outputs/train_results/' + self.args.task_name + '/' + self.dataset_name + '/' + self.args.model + '/' + self.args.model_id + '/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        path = os.path.join(self.args.checkpoints, self.args.task_name, self.args.model, self.dataset_name, self.args.model_id, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion(type=self.args.loss_type)

        if self.args.lradj == "onecycle":
            # The learning rate will increate from max_lr / div_factor to max_lr in the first pct_start * total_steps steps,
            # and decrease smoothly to max_lr / final_div_factor then.
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer=model_optim,
                max_lr=self.args.learning_rate,
                steps_per_epoch=len(train_loader),
                epochs=self.args.train_epochs,
                pct_start=0.2,
            )

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        step = 0
        train_losses = []
        for epoch in range(self.args.train_epochs):
            if self.args.use_comet:
                self.experiment.log_current_epoch(epoch)
            iter_count = 0
            train_loss = []
            recon_losses = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                step += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.model == 'RePatch':
                            outputs, mask = self.model(batch_x)
                        else:
                            outputs, mask, pretrain_label = self.model(batch_x)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        self.mask = mask if self.args.pretrain_mask_ratio > 0 else None
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                else:
                    if self.args.model == 'RePatch':
                        outputs, patch_mask_ln, y_meanstd = self.model(batch_x) 
                    else:
                        outputs, mask, pretrain_label = self.model(batch_x)

                    f_dim = -1 if self.args.features == 'MS' else 0

                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                    if self.args.mustd_loss:
                        ymeanstd = torch.permute(y_meanstd, (0, 2, 1)) 
                        ymean = ymeanstd[:, 0, :].unsqueeze(1) 
                        ystd = ymeanstd[:, 1, :].unsqueeze(1)
                        _ = self.model.mustd_model.revin_in(batch_x, "norm")
                        norm_y = self.model.mustd_model.revin_out(batch_y, "norm") 
                        loss_mu = criterion(
                            self.model.mustd_model.revin_out.mean - self.model.mustd_model.revin_in.mean, ymean
                        )
                        loss_std = criterion(
                            self.model.mustd_model.revin_out.stdev - self.model.mustd_model.revin_in.stdev, ystd
                        )
                        loss_decode = criterion(outputs, norm_y)
                        outputs = outputs * (ystd + self.model.mustd_model.revin_in.stdev) + (ymean + self.model.mustd_model.revin_in.mean)
                        loss_all = criterion(
                            outputs,
                            batch_y,
                        )

                        if self.args.freq_loss:
                            recon_loss = loss_all * 0.6 + self._freq_criterion(outputs, batch_y) * 0.4
                        else:
                            recon_loss = loss_all
                    else:
                        recon_loss = criterion(outputs, batch_y)

                    patch_loss = torch.zeros_like(recon_loss)
                    loss = recon_loss + 0.7 * patch_loss
                    train_loss.append(loss.item())
                    recon_losses.append(recon_loss.item())
                    if self.args.use_comet:
                        self.experiment.log_metric("pred_loss", recon_loss.item(), step=step)
                        self.experiment.log_metric("learning_rate", model_optim.param_groups[0]['lr'], step=step)

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | pred loss: {2:.4f} | patch loss: {3:.4f} | total loss: {4:.4f} | mean: {5:.4f}".format(i + 1, epoch + 1, recon_loss.item(), patch_loss.item(), loss.item(), np.mean(train_loss)))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()
                    if self.args.lradj == "onecycle":
                        scheduler.step()
            
            input_x = batch_x.detach().cpu().numpy()[0, :, -1]
            # gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
            # pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
            gt = batch_y.detach().cpu().numpy()[0, :, -1]
            pd = outputs.detach().cpu().numpy()[0, :, -1]
            test_folder_path = os.path.join(folder_path, 'pred_result')
            if not os.path.exists(test_folder_path):
                os.makedirs(test_folder_path)

            try:
                if self.args.pretrain:
                    visual(gt, pd, os.path.join(test_folder_path, str(epoch + 1) + '.pdf'))
                else:
                    visual(gt, pd, os.path.join(test_folder_path, str(epoch + 1) + '.pdf'))
            except Exception as e:
                print('Error in visualizing the result:', e)

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)
            if self.args.use_comet:
                self.experiment.log_metric("pred_loss_epoch", np.mean(recon_losses), epoch=epoch)
                self.experiment.log_metric("train_loss_epoch", train_loss, epoch=epoch)
                self.experiment.log_metric("vali_loss_epoch", vali_loss, epoch=epoch)
                self.experiment.log_metric("test_loss_epoch", test_loss, epoch=epoch)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break
            
            if self.args.lradj != 'onecycle':
                adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model
    
    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        self.dataset_name = self.args.data_path.split('.')[0]
        if test:
            path = os.path.join(self.args.checkpoints, self.args.task_name, self.args.model, self.dataset_name, self.args.model_id, setting)
            model_file = os.path.join(path, 'checkpoint.pth')
            print('loading model: ', model_file)
            self.model.load_state_dict(torch.load(model_file))

        preds = []
        trues = []

        folder_path = './outputs/test_results/' + self.args.task_name + '/' + self.dataset_name + '/' + self.args.model + '/' + self.args.model_id + '/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        visual_nums = 30
        if self.dataset in ['ETTm1', 'ETTm2']:
            visual_period = 20
        else:
            visual_period = len(test_loader) // visual_nums if len(test_loader) >= visual_nums else 1
        self.model.eval()
        test_idx = 0
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.model == 'RePatch':
                            outputs, patch_mask_ln = self.model(batch_x)
                        else:
                            outputs, mask, pretrain_label = self.model(batch_x)
                else:
                    if self.args.model == 'RePatch':
                        # outputs, split_points, split_probs = self.model(batch_x)
                        outputs, patch_mask_ln, y_meanstd = self.model(batch_x)
                    else:
                        outputs, mask, pretrain_label = self.model(batch_x) 

                f_dim = -1 if self.args.features == 'MS' else 0
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                if self.args.mustd_loss:
                    _ = self.model.mustd_model.revin_in(batch_x, "norm")
                    norm_y = self.model.mustd_model.revin_out(batch_y, "norm")
                    ymeanstd = torch.permute(y_meanstd, (0, 2, 1))
                    ymean = ymeanstd[:, 0, :].unsqueeze(1)
                    ystd = ymeanstd[:, 1, :].unsqueeze(1)
                    outputs = outputs * (ystd.detach() + self.model.mustd_model.revin_in.stdev) + (ymean.detach() + self.model.mustd_model.revin_in.mean)

                if outputs.dim() == 4:
                    B, n_patch, n_vars, patch_len = outputs.shape
                    outputs = outputs.permute(0, 1, 3, 2).reshape(B, n_patch*patch_len, n_vars)
                if batch_y.dim() == 4:
                    B, n_patch, n_vars, patch_len = batch_y.shape
                    batch_y = batch_y.permute(0, 1, 3, 2).reshape(B, n_patch*patch_len, n_vars)

                
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                if test_data.scale and self.args.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)


                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                if i % visual_period == 0:
                    test_idx = i * test_loader.batch_size
                    inputs = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = inputs.shape
                        inputs = test_data.inverse_transform(inputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    
                    input_x = inputs[0, :, -1]
                    gt = true[0, :, -1]
                    pd = pred[0, :, -1]
                    test_folder_path = os.path.join(folder_path, 'pred_result')
                    if not os.path.exists(test_folder_path):
                        os.makedirs(test_folder_path)
                    try:
                        if self.args.pretrain:
                            visual(gt, pd, os.path.join(test_folder_path, str(i) + '.pdf'), mask=mask[0, -1, :].detach().cpu().numpy())
                        else:
                            visual(gt, pd, os.path.join(test_folder_path, str(i) + '.pdf'))
                    except Exception as e:
                        print('Error in visualizing the result:', e)
                 
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        # result save
        folder_path = './outputs/results/' + self.args.task_name + '/' + self.dataset_name + '/' + self.args.model + '/' + self.args.model_id + '/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # dtw calculation
        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw = np.array(dtw_list).mean()
        else:
            dtw = 'Not calculated'

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
        f = open("result_long_term_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        # np.save(folder_path + 'pred.npy', preds)
        # np.save(folder_path + 'true.npy', trues)

        return
