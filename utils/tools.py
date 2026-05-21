import os

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd
import math
from utils.metrics import MAE, MSE

plt.switch_backend('agg')

def diffs_to_soft_labels(diffs, centers, temperature=0.1):
    diffs = diffs.unsqueeze(1)
    centers = centers.unsqueeze(0)
    negative_squared_distances = -((diffs - centers) ** 2)
    soft_label_matrix = F.softmax(negative_squared_distances / temperature, dim=1)

    return soft_label_matrix

def calculate_entropy(prob_tensor):
    log_probs = torch.log(prob_tensor + 1e-12)
    entropy = -torch.sum(prob_tensor * log_probs, dim=-1) 
    return entropy

def adjust_learning_rate(optimizer, epoch, args):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == 'type3':
        lr_adjust = {epoch: args.learning_rate if epoch < 3 else args.learning_rate * (0.9 ** ((epoch - 3) // 1))}
    elif args.lradj == "cosine":
        lr_adjust = {epoch: args.learning_rate /2 * (1 + math.cos(epoch / args.train_epochs * math.pi))}
    elif args.lradj == "const":
        lr_adjust = {epoch: args.learning_rate}
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))


class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.val_loss_min = val_loss


class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class StandardScaler():
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean
    

def find_breakpoints(indices):
    breaks = np.where(np.diff(indices) > 1)[0] + 1
    segments = np.split(indices, breaks)
    return segments


def visual(true, preds=None, name='./pic/test.pdf', mask=None):
    plt.figure()
    if mask is not None:
        label_flag = True
        preds_0 = preds[mask == 0]  
        preds_1 = preds[mask == 1] 
        trus_0 = true[mask == 0]  
        trus_1 = true[mask == 1]
        indices_0 = np.where(mask == 0)[0]  
        indices_1 = np.where(mask == 1)[0] 
        segments_0 = find_breakpoints(indices_0)
        segments_1 = find_breakpoints(indices_1)
        for seg in segments_1:
            seg_mask = (indices_1 >= seg[0]) & (indices_1 <= seg[-1])
            if label_flag:
                plt.plot(indices_1[seg_mask], preds_1[seg_mask], 'r', linewidth=2, label='Prediction[masked]')
                plt.plot(indices_1[seg_mask], trus_1[seg_mask], 'b', linewidth=2, label='GroundTruth[masked]')
                label_flag = False
            else:
                plt.plot(indices_1[seg_mask], preds_1[seg_mask], 'r', linewidth=2)
                plt.plot(indices_1[seg_mask], trus_1[seg_mask], 'b', linewidth=2)
        label_flag = True
        for seg in segments_0:
            seg_mask = (indices_0 >= seg[0]) & (indices_0 <= seg[-1])
            if label_flag:
                plt.plot(indices_0[seg_mask], preds_0[seg_mask], 'r--', linewidth=1, label='Prediction')
                plt.plot(indices_0[seg_mask], trus_0[seg_mask], 'b--', linewidth=1, label='GroundTruth')
                label_flag = False
            else:
                plt.plot(indices_0[seg_mask], preds_0[seg_mask], 'r--', linewidth=1)
                plt.plot(indices_0[seg_mask], trus_0[seg_mask], 'b--', linewidth=1)
    else:
        if preds is not None:
            plt.plot(preds, label='Prediction', linewidth=2)
            _mae, _mse = MAE(preds, true), MSE(preds, true)
            info = 'MAE:{:.4f}, MSE:{:.4f}'.format(_mae, _mse)
            plt.title(info)
        plt.plot(true, label='GroundTruth', linewidth=2)
    plt.legend()
    plt.savefig(name, bbox_inches='tight')
    plt.close()


def adjustment(gt, pred):
    anomaly_state = False
    for i in range(len(gt)):
        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
            anomaly_state = True
            for j in range(i, 0, -1):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
            for j in range(i, len(gt)):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
        elif gt[i] == 0:
            anomaly_state = False
        if anomaly_state:
            pred[i] = 1
    return gt, pred


def cal_accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true)


# # def fetch_template(model):
# #     for name, param in model.named_parameters():
# #         if name == 'pretrained_model.template':
# #             template = param.data.cpu().numpy()
# #             print('Template: ', template)
# #     return template

# def fetch_template(model, configs=None):
#     for name, param in model.named_parameters():
#         if name == 'pretrained_model.u':
#             u = param.data.cpu().numpy()
#     upper = int(0.5 * (configs.S - 1) // 2)
#     template = upper * np.tanh(u)
#     print('Template: ', template)
#     return template