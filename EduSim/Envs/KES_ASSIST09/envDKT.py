# -*- coding:utf-8 _*-


import os
import sys
cur_path = os.path.abspath(os.path.dirname(__file__))
sys.path.append(cur_path[:cur_path.find('PKSD')] + 'PKSD')  # 这里要改为你自己的项目的主目录
from EduSim.Envs.agent_utils import get_proj_path, get_raw_data_path
import torch
import torch.nn as nn
from torch.utils.data.dataset import Dataset
from torch.utils.data import DataLoader
import numpy as np
import random
from sklearn.metrics import mean_squared_error
from math import sqrt
from sklearn import metrics
from sklearn.metrics import r2_score
from EduSim.Envs.deep_model import DKTnet
import json
import os


class ASSIST09DataSet(Dataset):
    def __init__(self, data_path, num_skills, feature_dim, max_sequence_length):
        data = np.load(data_path)
        # 1~167编号
        problem, skill_num, problem_num, y, skill, real_len = data['problem'], data['skill_num'], data['problem_num'], data['y'], data['skill'], data['real_len']
        # 共存储了3841个学生的做题记录，最长长度为200，共167个skill，一万多个problem，这里使用skill的记录
        self.data_all = []
        for i in range(skill.shape[0]):
            self.data_all.append([])
            for j in range(real_len[i]):
                self.data_all[i].append([int(skill[i, j]), int(y[i, j])])

        self.data_path = data_path
        self.feature_dim = feature_dim
        self.num_skills = num_skills
        self.max_sequence_length = max_sequence_length

    # 获取单条数据
    def __getitem__(self, index):
        data = self.data_all[index]
        # 一行是一个list，每个元素是[exer_id, 0 or 1]
        session = self.get_feature_matrix(data)
        return session  # [max_sequence_length, feature_dim]

    # 数据集长度
    def __len__(self):
        return len(self.data_all)

    def get_feature_matrix(self, session):
        """ASSISTments2015需要考虑problem id-1的问题"""
        input_data = torch.FloatTensor(self.max_sequence_length, self.feature_dim).to(torch.device("cuda"))
        input_data.zero_()
        # 对输入x进行编码
        j = 0
        while j < self.max_sequence_length and j < len(session):
            problem_id = session[j][0] - 1
            if session[j][1] == 0:  # 对应问题回答错误
                input_data[j][problem_id] = 1.0
            elif session[j][1] == 1:  # 对应问题回答正确
                input_data[j][problem_id + self.num_skills] = 1.0
            j += 1
        return input_data


class EnvDKTtrainer(object):
    def __init__(self, num_skills, train_goal='env_DKT'):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_skills = num_skills
        self.feature_dim = 2 * self.num_skills
        # 实验设置
        self.train_goal = train_goal  # env_DKT, agent_DKT
        self.test_only = False
        print('Current training goal is:' + self.train_goal)

        # 训练参数
        self.env_dkt_data_path = f'{get_raw_data_path()}/ASSISTments2009/assist09.npz'
        self.max_sequence_length = 200
        self.epoch_num = 10
        self.test_acc = 0.0
        self.test_auc = 0.0
        self.val_max_auc = 0.0
        self.test_max_auc = 0.0
        if self.train_goal == 'env_DKT':
            self.weight_path = f'{get_proj_path()}/EduSim/Envs/KES_ASSIST09/meta_data/env_weights/'
            os.makedirs(self.weight_path, exist_ok=True)
        elif self.train_goal == 'agent_DKT':
            self.weight_path = f'{get_proj_path()}/EduSim/Envs/KES_ASSIST09/meta_data/agent_weights/'
            os.makedirs(self.weight_path, exist_ok=True)

        # 超参数
        self.learning_rate = 0.001
        self.embed_dim = 64  # from paper
        self.hidden_size = 128  # from paper
        self.batch_size = 16

        # 数据集
        self.dataset = ASSIST09DataSet(f'{self.env_dkt_data_path}', self.num_skills, self.feature_dim, self.max_sequence_length)
        self.train_size = int(0.8 * len(self.dataset))
        self.val_size = int(0.1 * len(self.dataset))
        self.test_size = len(self.dataset) - self.train_size - self.val_size
        self.train_dataset, self.val_dataset, self.test_dataset = torch.utils.data.random_split(self.dataset, [self.train_size, self.val_size, self.test_size])
        self.train_loader = DataLoader(dataset=self.train_dataset, batch_size=self.batch_size)
        self.val_loader = DataLoader(dataset=self.val_dataset, batch_size=self.batch_size)
        self.test_loader = DataLoader(dataset=self.test_dataset, batch_size=self.batch_size)

        # 模型
        self.DKTnet = DKTnet(input_size=self.feature_dim,
                             emb_dim=self.embed_dim,
                             hidden_size=self.hidden_size,
                             num_skills=self.num_skills,
                             nlayers=2,
                             dropout=0).to(self.device)

        # 优化器设置
        self.optimizer = torch.optim.Adam(self.DKTnet.parameters(), lr=self.learning_rate)
        self.loss_f = nn.BCEWithLogitsLoss()

        # test or case study of a model
        if self.test_only:
            self.DKTnet.load_state_dict(torch.load(f'{self.weight_path}ValBest.pt', map_location=self.device))
            # self.case_study()
            self.test(name='Test', dataloader=self.test_loader)
            assert 0

    def train(self):
        # 开始训练
        train_loss_list = []
        correct = 0
        true_labels = []
        pred_probs = []
        for epoch in range(self.epoch_num):
            for i, batch_data in enumerate(self.train_loader):
                self.optimizer.zero_grad()
                batch_data = batch_data.to(self.device)  # [batch_size,sequence_length,input_size]
                output = self.DKTnet(batch_data)
                batch_pred_probs, batch_true_labels, sequence_lengths, loss = self.compute_loss(output, batch_data)
                loss.backward()
                # torch.nn.utils.clip_grad_norm_(self.DKTnet.parameters(), 20)
                self.optimizer.step()
                train_loss_list.append(loss.cpu().item())
                if i % 50 == 0:
                    print(f"epcoh:{epoch + 1}  iteration:{i}   loss:{np.mean(train_loss_list):.6f}")

                batch_pred_labels = (batch_pred_probs >= 0.5).long()
                for j in range(batch_pred_labels.size(0)):
                    if sequence_lengths[j] == 1:
                        continue
                    correct += batch_pred_labels[j, 0:sequence_lengths[j] - 1].eq(batch_true_labels[j, 1:sequence_lengths[j]]) \
                        .sum().item()
                    for p in batch_pred_probs[j, 0:sequence_lengths[j] - 1].contiguous().view(-1):
                        pred_probs.append(p.item())
                    for t in batch_true_labels[j, 1:sequence_lengths[j]].contiguous().view(-1):
                        true_labels.append(t.item())

            acc = correct / len(true_labels)
            auc = metrics.roc_auc_score(true_labels, pred_probs)
            print(f'train acc:{acc}')
            print(f'train auc:{auc}')
            self.test('Val', self.val_loader)

        self.test('test', self.test_loader)

    def test(self, name, dataloader):
        print(f'...testing on {name} ...')
        self.DKTnet.eval()
        test_loss = 0
        correct = 0
        true_labels = []
        pred_probs = []
        with torch.no_grad():
            for i, batch_data in enumerate(dataloader):
                batch_data = batch_data.to(self.device)
                y_hat = self.DKTnet(batch_data)
                batch_pred_outs, batch_true_labels, sequence_lengths, batch_loss = self.compute_loss(y_hat, batch_data)
                test_loss += batch_loss.item()
                batch_pred_labels = (batch_pred_outs >= 0.5).long()

                for j in range(batch_pred_labels.size(0)):
                    if sequence_lengths[j] == 1:
                        continue
                    correct += batch_pred_labels[j, 0:sequence_lengths[j] - 1].eq(batch_true_labels[j, 1:sequence_lengths[j]]) \
                        .sum().item()
                    for p in batch_pred_outs[j, 0:sequence_lengths[j] - 1].contiguous().view(-1):
                        pred_probs.append(p.item())
                    for t in batch_true_labels[j, 1:sequence_lengths[j]].contiguous().view(-1):
                        true_labels.append(t.item())

            test_loss /= (i + 1)

        acc = correct / len(pred_probs)
        auc = metrics.roc_auc_score(true_labels, pred_probs)
        print(f'Test result: Average loss: {test_loss:.6f}  '
              f'acc: {correct}/{len(pred_probs)}={acc}  '
              f'auc: {auc}')
        self.DKTnet.train()

        if name == 'Val':
            if self.val_max_auc < auc:
                self.val_max_auc = auc
                cur_weight = self.DKTnet.state_dict()
                torch.save(cur_weight, f'{self.weight_path}ValBest.pt')
        else:
            self.test_acc = acc
            self.test_auc = auc

    def compute_loss(self, output, batch_data):
        sequence_lengths = [int(torch.sum(sample).detach()) for sample in batch_data]
        target_corrects = torch.tensor([], dtype=torch.int64).to(self.device)
        target_ids = torch.tensor([], dtype=torch.int64).to(self.device)
        output = output.permute(1, 0, 2)
        for episode in range(batch_data.size(0)):
            tmp_target_id = torch.argmax(batch_data[episode, :, :].cpu(), -1)
            ones = torch.ones(tmp_target_id.size())
            zeros = torch.zeros(tmp_target_id.size())
            # [sequence_length, 1]
            target_correct = torch.where(tmp_target_id > self.num_skills - 1, ones, zeros).to(self.device).unsqueeze(
                1).unsqueeze(0)
            target_id = torch.where(tmp_target_id > self.num_skills - 1, tmp_target_id - self.num_skills, tmp_target_id) \
                .to(self.device)  # [sequence_length]
            # target_id注意需要整体位移一格
            target_id = torch.roll(target_id, -1, 0).unsqueeze(1).unsqueeze(0)  # [1, sequence_length, 1]
            # 放入bacht里面
            target_ids = torch.cat((target_ids, target_id), 0)  # [bz, sequence_length, 1]
            target_corrects = torch.cat((target_corrects, target_correct))
        logits = output.gather(2, target_ids)  # [bz,sequence_length,num_skills] -> [bz,sequence_length, 1]
        preds = torch.sigmoid(logits)
        loss = torch.tensor([0.0]).to(self.device)
        for i, sequence_length in enumerate(sequence_lengths):
            if sequence_length == 1:
                continue
            loss += self.loss_f(logits[i, 0:sequence_length - 1], target_corrects[i, 1:sequence_length])
        return preds, target_corrects, sequence_lengths, loss

    def case_study(self):
        print('case_studying...')
        with torch.no_grad():
            for i, batch_data in enumerate(self.test_loader):
                batch_data = batch_data.to(self.device)
                y_hat = self.DKTnet(batch_data)
                batch_pred_labels, batch_true_labels, sequence_lengths, batch_loss = self.compute_loss(y_hat, batch_data)

                if sequence_lengths[i] < 80 or sequence_lengths[i] > 200:
                    continue

                ones = torch.ones(batch_pred_labels.size()).to(self.device)
                zeors = torch.zeros(batch_pred_labels.size()).to(self.device)  # [bz, sequence_length, 1]
                batch_pred_labels = torch.where(batch_pred_labels > 0.5, ones, zeors)
                with open(f'{get_proj_path()}/EduSim/Envs/KES_ASSIST09/meta_data/caseStudy.txt', mode='w') as f:
                    # 记录sequence length
                    print('sequence_length:', file=f)
                    f.write(str(sequence_lengths[i]))
                    print('\n', file=f)

                    # 记录ground truth logs
                    print('GroundTruth:', file=f)
                    for j in range(sequence_lengths[i]):
                        one_id = torch.argmax(batch_data[i][j])
                        if one_id >= self.num_skills:
                            log = [int(one_id.detach().cpu()) - self.num_skills, 1]
                        else:
                            log = [int(one_id.detach().cpu()), 0]
                        f.write(str(log))
                    # f.write('\n' + str(list(batch_true_labels[i][1:sequence_lengths[i]].squeeze(1).detach().cpu())))

                    # 记录pred logs
                    print('\n', file=f)
                    print('preds:\n', file=f)
                    for j in range(sequence_lengths[i] - 1):
                        one_id = torch.argmax(batch_data[i][j + 1])
                        if one_id >= self.num_skills:
                            question = int(one_id.detach().cpu()) - self.num_skills
                        else:
                            question = int(one_id.detach().cpu())

                        answer = int(batch_pred_labels[i][j].detach().cpu())

                        log = [question, answer]
                        f.write(str(log))

                    # 记录正确率
                    correct = 0
                    correct += batch_pred_labels[i, 0:sequence_lengths[i] - 1] \
                        .eq(batch_true_labels[i, 1:sequence_lengths[i]]).sum().item()
                    f.write('\ncorrect num:')
                    f.write(str(correct) + '\n')
                    f.write('Accuracy:{}/{} ({:.0f}%)'.format(correct, int(sequence_lengths[i] - 1),
                                                              100. * correct / int(sequence_lengths[i] - 1)))
                    break


if __name__ == '__main__':
    # os.environ["CUDA_VISIBLE_DEVICES"] = "7"
    print('cuda_ava:' + str(torch.cuda.is_available()))
    handler = EnvDKTtrainer(num_skills=167, train_goal='env_DKT')
    handler.train()
    handler_A = EnvDKTtrainer(num_skills=167, train_goal='agent_DKT')
    handler_A.train()
