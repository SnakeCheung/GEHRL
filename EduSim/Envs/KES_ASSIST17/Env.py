
from copy import deepcopy
import networkx as nx
import random
from EduSim.Envs.meta import Env

import numpy as np
from EduSim.Envs.KES_ASSIST17.meta.Learner import LearnerGroup, Learner
from EduSim.Envs.shared.KSS_KES import episode_reward
from EduSim.spaces import ListSpace
from EduSim.deep_model import KTnet
from longling import json_load, path_append, abs_current_dir
import json
from .meta import KESASSISTScorer
import torch
import time
from EduSim.Envs.meta import Item
from EduSim.Envs.meta import Env
from EduSim.Envs.agent_utils import *
import pickle
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
import copy

__all__ = ["KESASSIST17Env"]

    
class KESASSIST17Env(Env):
    def __init__(self, dataRec_path, seed=None, cudaDevice=None):
        super().__init__()
        self.target_type = 'portion'
        self.type = 'KES'
        self.env_name = 'KESassist17'
        self.random_state = np.random.RandomState(seed)
        self.graph_embeddings = get_graph_embeddings('KES_ASSIST17')
        # self.word2vec_model = Word2Vec.load(f'{get_proj_path()}/EduSim/Envs/meta_data/ASSISTwvModel.pt')
        self.dataRec_path = dataRec_path

        # 获得知识图
        self.knowledge_structure = nx.DiGraph()
        with open(f"{get_proj_path()}/data/dataProcess/assist17/nxgraph.pkl", "rb") as file:
            self.knowledge_structure = pickle.loads(file.read())
        # 打印topo_order
        self._topo_order = list(nx.topological_sort(self.knowledge_structure))
        # print(self._topo_order)
        assert not list(nx.algorithms.simple_cycles(self.knowledge_structure)), "loop in DiGraph"

        # 设置item_base
        self.num_skills = 102
        self.max_sequence_length = 300
        self.feature_dim = 2 * self.num_skills
        self.embed_dim = 128  # from paper
        self.hidden_size = 256  # from paper
        self.item_list = [i for i in range(self.num_skills)]
        self.learning_item_base = [Item(item_id=i, knowledge=i) for i in self.item_list]

        # KTnet
        self.device = torch.device(
            cudaDevice if cudaDevice is not None else
            ("cuda" if torch.cuda.is_available() else "cpu")
        )
        dkt_para_dict = {
            'input_size': self.feature_dim,
            'emb_dim': self.embed_dim,
            'hidden_size': self.hidden_size,
            'num_skills': self.num_skills,
            'nlayers': 2,
            'dropout': 0.01,
        }
        self.KTnet = KTnet(dkt_para_dict)
        directory = f'{get_proj_path()}/EduSim/Envs/KES_ASSIST17/meta_data'
        dkt_file = f'{directory}/env_weights/ValBest.ckpt'
        # dkt_file = f'{directory}/env_weights/SelectedValBest.pt'
        if os.path.exists(dkt_file):
            state_dict = torch.load(dkt_file, map_location=self.device)
            if "embedding_layer.bias" in state_dict:
                del state_dict["embedding_layer.bias"]
            self.KTnet.load_state_dict(state_dict, strict=False)

        self.scorer = KESASSISTScorer()

        self.action_space = ListSpace(self.item_list, seed=seed)  # 获得agent的action space

        # learners
        self.learners = LearnerGroup(self.dataRec_path, seed=seed)  # learners有知识结构图和随机种子两个属性
        self._learner = None
        self._initial_score = None
        self.episode_start_time = time.time()
        self.episode_end_time = time.time()

        # self._learner = next(self.learners)  # 构建learner（learning target、state、knowledge_structure）
        # self.update_learner_state()
        # self.fixed_learner = copy.deepcopy(self._learner)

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
            return knowledge_response
        elif reduce == "sum":
            return np.sum([v for _, v in knowledge_response.values()])  # np.sum   []:list   knowledge_response
        elif reduce in {"mean", "ave"}:
            return np.average([v for _, v in knowledge_response.values()])
        else:
            raise TypeError("unknown reduce type %s" % reduce)  # unknown reduce type

    def update_learner_state(self):
        logs = self._learner.profile['logs']
        sequence_length = len(logs)
        input_data = self.get_feature_matrix(logs).unsqueeze(0)  # [bz,sequence_length,feture_dim]
        with torch.no_grad():
            self._learner._state = torch.sigmoid(self.KTnet(input_data).permute(1, 0, 2).squeeze(0)[sequence_length - 1])

    def begin_episode(self, *args, **kwargs):
        self._learner = next(self.learners)  # 构建learner（learning target、state、knowledge_structure）
        if self.target_type == 'all':
            self._learner._target = set(range(self.num_skills))
        self.update_learner_state()
        self._initial_score = self._exam(self._learner)  # 测试learner初始的学习成绩
        while self._initial_score >= len(self._learner.target):
            self._learner = next(self.learners)  # 构建learner（learning target、state、knowledge_structure）
            if self.target_type == 'all':
                self._learner._target = set(range(self.num_skills))
            self.update_learner_state()
            self._initial_score = self._exam(self._learner)  # 测试learner初始的学习成绩

        # self._learner = copy.deepcopy(self.fixed_learner)
        # # # dif targets
        # # self._learner._target = set(self.random_state.choice(len(self.knowledge_structure), self.random_state.randint(3, len(self.knowledge_structure))))
        # # self._learner.learning_model._target = self._learner._target
        # # one targets
        # # self._learner._target = set(list([2, 3, 5, 8]))
        # # self._learner.learning_model._target = self._learner._target
        #
        # self._initial_score = self._exam(self._learner)  # 测试learner初始的学习成绩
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
            return "target: %s, state: %s" % (
                self._learner.target, dict(self._exam(self._learner))
            )

    def get_feature_matrix(self, session):
        input_data = torch.FloatTensor(max(1, len(session)), self.feature_dim).to(self.device)
        input_data.zero_()
        # 对输入x进行编码
        j = 0
        while j < len(session):
            problem_id = session[j][0]
            if session[j][1] == 0:  # 对应问题回答错误
                input_data[j][problem_id] = 1.0
            elif session[j][1] == 1:  # 对应问题回答正确
                input_data[j][problem_id + self.num_skills] = 1.0
            j += 1
        return input_data
