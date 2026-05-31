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
# -*- coding:utf-8 _*-
import pickle
import time
import os
import networkx as nx
import numpy as np
import torch

from EduSim.Envs.KES_ASSIST12.meta.Learner import LearnerGroup, Learner
from EduSim.spaces import ListSpace
from EduSim.deep_model import KTnet
from EduSim.Envs.meta import Item
from EduSim.Envs.meta import Env
from EduSim.Envs.shared.KSS_KES import episode_reward
from EduSim.utils import get_proj_path, get_graph_embeddings

from .meta import KESASSISTScorer
__all__ = ["KESASSIST12Env"]


class KESASSIST12Env(Env):
    def __init__(self, dataRec_path, seed=None):
        super().__init__()
        self.type = 'KES'
        self.env_name = 'KESassist12'
        self.random_state = np.random.RandomState(seed)
        self.graph_embeddings = get_graph_embeddings('KES_ASSIST12')
        self.dataRec_path = dataRec_path

        # 获得知识图
        self.knowledge_structure = nx.DiGraph()
        with open(f"{get_proj_path()}/data/dataProcess/assist12/nxgraph.pkl", "rb") as file:
            self.knowledge_structure = pickle.loads(file.read())
        # 打印topo_order
        self._topo_order = list(nx.topological_sort(self.knowledge_structure))
        # print(self._topo_order)
        assert not list(nx.algorithms.simple_cycles(self.knowledge_structure)), "loop in DiGraph"

        # 设置item_base
        self.num_skills = 265
        self.max_sequence_length = 300
        self.feature_dim = 2 * self.num_skills
        self.embed_dim = 128
        self.hidden_size = 256
        self.item_list = [i for i in range(self.num_skills)]
        self.learning_item_base = [Item(item_id=i, knowledge=i) for i in self.item_list]

        # KTnet
        dkt_para_dict = {
            'input_size': self.feature_dim,
            'emb_dim': self.embed_dim,
            'hidden_size': self.hidden_size,
            'num_skills': self.num_skills,
            'nlayers': 2,
            'dropout': 0.01,
        }
        self.KTnet = KTnet(dkt_para_dict)
        directory = f'{get_proj_path()}/EduSim/Envs/KES_ASSIST12/meta_data'
        dkt_file = f'{directory}/env_weights/ValBest.ckpt'
        if os.path.exists(dkt_file):
            param_dict = torch.load(dkt_file, weights_only=False)
            self.KTnet.load_state_dict(param_dict)
        else:
            raise ValueError('dkt net not trained yet!')
        self.scorer = KESASSISTScorer()
        self.action_space = ListSpace(self.item_list, seed=seed)  # 获得agent的action space

        # learners
        self.learners = LearnerGroup(self.dataRec_path, seed=seed)  # learners有知识结构图和随机种子两个属性
        self._learner = None
        self._initial_score = None
        self.episode_start_time = time.time()
        self.episode_end_time = time.time()

    @property
    def parameters(self) -> dict:
        return {
            "action_space": self.action_space
        }

    def learn_and_test(self, learner: Learner, item_id):
        state = learner.state
        score = self.scorer.response_function(state, item_id)
        learner.learn(item_id, score)  # 添加学习记录
        self.update_learner_state()
        return item_id, score

    def _exam(self, learner: Learner, detailed=False, reduce="sum") -> (dict, int, float):
        state = learner.state
        knowledge_response = {}  # dict
        for test_item in learner.target:
            knowledge_response[test_item] = [test_item, self.scorer.response_function(state, test_item)]
        if detailed:
            return_thing = knowledge_response
        elif reduce == "sum":
            return_thing = np.sum([v for _, v in knowledge_response.values()])  # np.sum   []:list   knowledge_response
        elif reduce in {"mean", "ave"}:
            return_thing = np.average([v for _, v in knowledge_response.values()])
        else:
            raise TypeError("unknown reduce type %s" % reduce)  # unknown reduce type
        return return_thing

    def update_learner_state(self):
        logs = self._learner.profile['logs']
        sequence_length = len(logs)
        input_data = self.get_feature_matrix(logs).unsqueeze(0)  # [bz,sequence_length,feture_dim]
        self._learner._state = torch.sigmoid(
            self.KTnet(input_data).permute(1, 0, 2).squeeze(0)[sequence_length - 1])

    def begin_episode(self, *args, **kwargs):
        self._learner = next(self.learners)  # 构建learner（learning target、state、knowledge_structure）
        self.update_learner_state()
        self._initial_score = self._exam(self._learner)  # 测试learner初始的学习成绩
        while self._initial_score >= len(self._learner.target):
            self._learner = next(self.learners)  # 构建learner（learning target、state、knowledge_structure）
            self.update_learner_state()
            self._initial_score = self._exam(self._learner)  # 测试learner初始的学习成绩
        return self._learner.profile, self._exam(self._learner, detailed=True)  # learner的profile包含id、logs、target

    def end_episode(self, *args, **kwargs):
        observation = self._exam(self._learner, detailed=True)
        initial_score, self._initial_score = self._initial_score, None
        final_score = self._exam(self._learner)  # 只要一个总分的分数
        reward = episode_reward(initial_score, final_score, len(self._learner.target))
        done = final_score == len(self._learner.target)  # 因为是binary-score，如果总分与learning_target个数一致，则说明学习完成
        info = {"initial_score": initial_score, "final_score": final_score}
        self.episode_end_time = time.time()
        # print('episode_env_time:' + str(self.episode_end_time - self.episode_start_time))
        return observation, reward, done, info

    def step(self, learning_item_id, *args, **kwargs):  # point-wise
        a = self._exam(self._learner)  # 测试learner对于learning_target中的knowledge掌握情况
        observation = self.learn_and_test(self._learner, learning_item_id)
        b = self._exam(self._learner)  # 重新测试learner的掌握情况
        return observation, b - a, b == len(self._learner.target), None  # 两者之差作为reward

    def n_step(self, learning_path, *args, **kwargs):  # sequence-wise
        exercise_history = []
        a = self._exam(self._learner)
        for learning_item_id in learning_path:
            item_id, score = self.learn_and_test(self._learner, learning_item_id)
            exercise_history.append([item_id, score])
        b = self._exam(self._learner)
        return exercise_history, b - a, b == len(self._learner.target), None

    def reset(self):
        self._learner = None

    def render(self, mode='human'):
        if mode == "log":
            return_thing = "target: %s, state: %s" % (
                self._learner.target, dict(self._exam(self._learner))
            )
        else:
            return_thing = 'for else return'
        return return_thing

    def get_feature_matrix(self, session):
        input_data = np.zeros(shape=(max(1, len(session)), self.feature_dim), dtype=np.float32)
        # 对输入x进行编码
        j = 0
        while j < len(session):
            problem_id = session[j][0]
            if session[j][1] == 0:  # 对应问题回答错误
                input_data[j][problem_id] = 1.0
            elif session[j][1] == 1:  # 对应问题回答正确
                input_data[j][problem_id + self.num_skills] = 1.0
            j += 1
        return torch.tensor(input_data)
