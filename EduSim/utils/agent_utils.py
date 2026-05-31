# Copyright 2023 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
import os
import numpy as np
import torch
from torch import nn


def get_raw_data_path():
    return 'xxxx' # change to your raw data path


def get_proj_path(proj_name='GEHRL'):
    """
    :param item_name: 项目名称，如pythonProject
    :return:
    """
    # 获取当前所在文件的路径
    cur_path = os.path.abspath(os.path.dirname(__file__))

    # 获取根目录
    return cur_path[:cur_path.find(proj_name)] + proj_name


def mean_entropy_cal(dist):  # [bz, cat_num]
    return torch.mean(torch.sum(dist * torch.log(dist), dim=1))


def batch_cat_targets(DKT_states, targets, num_skills):
    target_tensor = torch.zeros((DKT_states.shape[0], num_skills), dtype=torch.float32)

    for i, sample in enumerate(targets):
        index = torch.tensor(sample, dtype=torch.int64)
        target_tensor[i, index] = 1.0  # pytorch中可以直接通过索引进行scatter操作

    return torch.cat((DKT_states, target_tensor), 1)  # [batch_size, 2*action_dim]


def get_feature_matrix(sequence, action_dim, embedding_dim, max_sequence_length=20):
    input_data = torch.zeros((max_sequence_length, embedding_dim))

    # one_hot:
    if sequence:
        index = torch.tensor([int(item[0]) if item[1] == 0 else int(item[0]) + action_dim for item in sequence],
                             dtype=torch.int64)
        input_data[:len(sequence)] = torch.nn.functional.one_hot(index, num_classes=embedding_dim).float()

    return input_data


def episode_reward_reshape(episode_log, episode_reward):
    # reward reshaping
    items = [log[0] for i, log in enumerate(episode_log[-1][3])]
    for i, el in enumerate(episode_log):
        # during learning session, reward is 0.0
        el[2] = 0.0

        # last step's reward is episode reward
        if i == len(episode_log) - 1:
            el[2] = episode_reward
            # item diversity reward
            if episode_reward <= 0:
                el[2] = -1.0 / (len(list(set(items))))


def sample_reward_reshape(score, next_score, targets):
    reward = 0
    for i in targets:
        if score[i] == 0 and next_score[i] == 1:
            reward += 1
    return reward


def compute_dkt_loss(output, batch_data):
    loss_f = nn.BCEWithLogitsLoss()
    num_skills = int(batch_data[0].shape[1] / 2)
    sequence_lengths = [int(torch.sum(sample)) for sample in batch_data]
    target_corrects = torch.tensor([])
    target_ids = torch.tensor([])
    output = output.permute(1, 0, 2)

    for episode in range(batch_data.shape[0]):
        tmp_target_id = torch.argmax(batch_data[episode, :, :], dim=-1)
        ones = torch.ones(tmp_target_id.shape, dtype=torch.float32)
        zeros = torch.zeros(tmp_target_id.shape, dtype=torch.float32)
        # [sequence_length, 1]
        target_correct = torch.where(tmp_target_id > num_skills - 1, ones, zeros).unsqueeze(1).unsqueeze(0)
        target_id = torch.where(tmp_target_id > num_skills - 1, tmp_target_id - num_skills, tmp_target_id)
        # target_id注意需要整体位移一格
        target_id = torch.roll(target_id, -1, 0).unsqueeze(1).unsqueeze(0)
        # 放入batch里面
        target_ids = mds_concat((target_ids, target_id), 0)
        target_corrects = mds_concat((target_corrects, target_correct), 0)
    logits = output.gather(dim=2, index=target_ids.to(torch.int64))
    loss = torch.tensor([0.0])
    for i, sequence_length in enumerate(sequence_lengths):
        if sequence_length <= 1:
            continue
        a = logits[i, 0:sequence_length - 1]
        b = target_corrects[i, 1:sequence_length]
        loss = loss + loss_f(a, b)
    return loss


def get_graph_embeddings(env_name):
    # node2vec
    if env_name == 'KSS':
        data_path = f'{get_proj_path()}/EduSim/Envs/meta_data/KSSGraphEmbedding.npy'
    elif env_name == 'KES_ASSIST09':
        data_path = f'{get_proj_path()}/data/dataProcess/assist09/ASSIST09GraphEmbedding.npy'
    elif env_name == 'KES_ASSIST12':
        data_path = f'{get_proj_path()}/data/dataProcess/assist12/ASSIST12GraphEmbedding.npy'
    elif env_name == 'KES_ASSIST15':
        data_path = f'{get_proj_path()}/data/dataProcess/assist15/ASSIST15GraphEmbedding.npy'
    elif env_name == 'KES_ASSIST17':
        data_path = f'{get_proj_path()}/data/dataProcess/assist17/ASSIST17GraphEmbedding.npy'
    elif env_name == 'KES_junyi':
        data_path = f'{get_proj_path()}/data/dataProcess/junyi/junyiGraphEmbedding.npy'
    elif env_name == 'KES_mooccube':
        data_path = f'{get_proj_path()}/data/dataProcess/mooccube/mooccubeGraphEmbedding.npy'
    else:
        raise ValueError('Wrong graph embedding data path')

    try:
        embeddings = np.load(data_path)
    except FileNotFoundError:
        embeddings = None
        print(f'no {data_path} yet')
    return embeddings


def mds_concat(tensor_list, axis):
    if tensor_list[0].shape[0] == 0:
        return_thing = tensor_list[1]
    else:
        return_thing = torch.cat(tensor_list, axis)
    return return_thing
