import os
import sys
cur_path = os.path.abspath(os.path.dirname(__file__))
sys.path.append(cur_path[:cur_path.find('PKSD')] + 'PKSD')  # 这里要改为你自己的项目的主目录
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data.dataset import Dataset
from torch.utils.data import DataLoader
from EduSim.Envs.agent_utils import get_proj_path, get_raw_data_path
import random
from sklearn.metrics import mean_squared_error
from math import sqrt
from sklearn import metrics
from sklearn.metrics import r2_score
from EduSim.Envs.deep_model import DKTnet
import json
import os
from longling import wf_open
from tqdm import tqdm


class MyDataset(Dataset):
    def __init__(self, data_path, num_skills, feature_dim, max_sequence_length):
        self.data_path = data_path
        self.feature_dim = feature_dim
        self.num_skills = num_skills
        self.max_sequence_length = max_sequence_length
        self.datatxt = []
        with open(self.data_path, 'r', encoding="utf-8") as f:
            self.datatxt = f.readlines()
        print(f'Total training {len(self.datatxt)} sessions ')
        # self.get_selected_data()

    # 获取单条数据
    def __getitem__(self, index):
        # assert 0
        line = self.datatxt[index]
        # 一行是一个二维list，每个元素是[exer_id, 0 or 1] exer_id(0,834)
        session = json.loads(line)
        session = self.get_feature_matrix(session)
        return session  # [max_sequence_length, feature_dim]

    # 数据集长度
    def __len__(self):
        return len(self.datatxt)

    def get_feature_matrix(self, session):
        input_data = torch.FloatTensor(self.max_sequence_length, self.feature_dim).to(torch.device("cuda"))
        input_data.zero_()
        # 对输入x进行编码
        j = 0
        while j < self.max_sequence_length and j < len(session):
            problem_id = session[j][0]
            if session[j][1] == 0:  # 对应问题回答错误
                input_data[j][problem_id] = 1.0
            elif session[j][1] == 1:  # 对应问题回答正确
                input_data[j][problem_id + self.num_skills] = 1.0
            j += 1
        return input_data

    def get_data_correct_rate(self):
        # 统计学生回答正确在数据集中的比例
        answer_cor_num = 0
        all_num = 0
        for i, line in enumerate(self.datatxt):
            # 一行是一个二维list，每个元素是[exer_id, 0 or 1] exer_id(0,834)
            session = json.loads(line)
            data = [log[1] for log in session]
            all_num += len(data)
            answer_cor_num += np.array(data).sum().item()
        print(f'1 in data rate:{answer_cor_num / all_num}')

    def get_selected_data(self):
        # 精选一些比较好的做题记录用于训练一个可能更好的DKT模拟环境
        if self.data_path != f'{get_raw_data_path()}/junyi/data/student_log_kt_None':
            raise ValueError('This function can only be used under env dkt training situation')

        env_selected_train_data_path = f'{get_proj_path()}/data/dataProcess/junyi/data/student_log_kt_None_selected'
        selecte_count = 0
        with wf_open(env_selected_train_data_path) as wf:
            for i, line in tqdm(enumerate(self.datatxt), 'writing in file'):
                # 一行是一个二维list，每个元素是[exer_id, 0 or 1] exer_id(0,834)
                session = json.loads(line)
                different_questions = set([log[0] for log in session])
                if len(different_questions) > 15:
                    selecte_count += 1
                    print(json.dumps(session), file=wf)
        print(f'final selected count:{selecte_count}')
        print(f'final selected rate:{selecte_count / len(self.datatxt)}')


class EnvDKTtrainer(object):
    def __init__(self, train_goal='env_DKT'):
        # 实验设置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with open(f'{get_proj_path()}/data/dataProcess/junyi/data/graph_vertex.json') as f:
            # exercise-id的对应字典，存储 {exercise_str:id},length即为835
            ku_dict = json.load(f)
        self.num_skills = len(ku_dict)
        self.feature_dim = 2 * self.num_skills
        # 实验设置
        """这里是每次跑之前要设置的"""
        self.train_goal = train_goal
        self.test_only = False
        self.env_selected_data_train = False
        print('Current training goal is:' + self.train_goal)
        """"""

        # 训练参数
        if self.env_selected_data_train:
            self.env_dkt_data_path = f'{get_proj_path()}/data/dataProcess/junyi/data/student_log_kt_None_selected'
        else:
            self.env_dkt_data_path = f'{get_raw_data_path()}/junyi/data/student_log_kt_None'
        self.agent_dkt_data_path = f'{get_proj_path()}/data/dataProcess/junyi/data/dataOff'
        self.max_sequence_length = 500
        self.epoch_num = 5
        self.test_acc = 0.0
        self.test_auc = 0.0
        self.val_max_auc = 0.0
        self.test_max_auc = 0.0
        if self.train_goal == 'env_DKT':
            self.data_path = self.env_dkt_data_path
            self.weight_path = f'{get_proj_path()}/EduSim/Envs/KES/meta_data/env_weights/'
            os.makedirs(self.weight_path, exist_ok=True)
        else:
            self.data_path = self.agent_dkt_data_path
            self.weight_path = f'{get_proj_path()}/EduSim/Envs/KES/meta_data/agent_weights/'
            os.makedirs(self.weight_path, exist_ok=True)

        # 超参数
        self.learning_rate = 0.001
        self.embed_dim = 600  # from paper
        self.hidden_size = 900  # from paper
        self.batch_size = 16

        # 数据集
        self.dataset = MyDataset(self.data_path, self.num_skills, self.feature_dim, self.max_sequence_length)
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
        # env_DKT如果设值threshold为0.5的话，ac为86%，如果设置为0.9则ac为75%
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
                if 'env' in self.train_goal and self.env_selected_data_train:
                    torch.save(cur_weight, f'{self.weight_path}SelectedValBest.pt')
                else:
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

                if sequence_lengths[i] < 80 or sequence_lengths[i] > 100:
                    continue

                ones = torch.ones(batch_pred_labels.size()).to(self.device)
                zeors = torch.zeros(batch_pred_labels.size()).to(self.device)  # [bz, sequence_length, 1]
                batch_pred_labels = torch.where(batch_pred_labels > 0.5, ones, zeors)
                with open(f'{get_proj_path()}/EduSim/Envs/KES/meta_data/caseStudy.txt', mode='w') as f:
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
    # os.environ["CUDA_VISIBLE_DEVICES"] = "3"
    print('cuda_ava:' + str(torch.cuda.is_available()))
    handler = EnvDKTtrainer(train_goal='env_DKT')
    handler.train()
    handler_A = EnvDKTtrainer(train_goal='agent_DKT')
    handler_A.train()
