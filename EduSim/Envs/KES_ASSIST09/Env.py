# -*- coding:utf-8 _*-

from copy import deepcopy
import networkx as nx
import random
from EduSim.Envs.meta import Env

import numpy as np
from EduSim.Envs.KES_ASSIST09.meta.Learner import KESASSIST09LeanerGroup, Learner
from EduSim.Envs.shared.KSS_KES import episode_reward
from EduSim.spaces import ListSpace
from EduSim.Envs.deep_model import DKTnet
from longling import json_load, path_append, abs_current_dir
import json
from .meta import KESASSIST09Scorer
import torch
import time
from EduSim.Envs.meta import Item
from EduSim.Envs.KES import KESEnv
from EduSim.Envs.agent_utils import *
import pickle
import matplotlib.pyplot as plt
from EduSim.Envs.agent_utils import get_proj_path
import copy

__all__ = ["KESASSIST09Env"]


class KESASSIST09Env(KESEnv):
    def __init__(self, dataRec_path, seed=None, cudaDevice=None):
        super().__init__(dataRec_path, seed)
        self.type = 'KES'
        self.env_name = 'KESassist09'
        self.random_state = np.random.RandomState(seed)
        self.graph_embeddings = get_graph_embeddings('KES_ASSIST09')
        # self.word2vec_model = Word2Vec.load(f'{get_proj_path()}/EduSim/Envs/meta_data/ASSIST09wvModel.pt')
        self.dataRec_path = dataRec_path

        # 获得知识图
        self.knowledge_structure = nx.DiGraph()
        with open(f"{get_proj_path()}/data/dataProcess/assist09/nxgraph.pkl", "rb") as file:
            self.knowledge_structure = pickle.loads(file.read())
        # 打印topo_order
        self._topo_order = list(nx.topological_sort(self.knowledge_structure))
        # print(self._topo_order)
        assert not list(nx.algorithms.simple_cycles(self.knowledge_structure)), "loop in DiGraph"

        # 设置item_base
        self.num_skills = 123
        self.max_sequence_length = 300
        self.feature_dim = 2 * self.num_skills
        self.embed_dim = 64
        self.hidden_size = 128
        self.item_list = [i for i in range(self.num_skills)]
        self.learning_item_base = [Item(item_id=i, knowledge=i) for i in self.item_list]

        # DKTnet
        self.device = cudaDevice
        self.DKTnet = DKTnet(input_size=self.feature_dim,
                             emb_dim=self.embed_dim,
                             hidden_size=self.hidden_size,
                             num_skills=self.num_skills,
                             nlayers=2).to(self.device)
        directory = f'{get_proj_path()}/EduSim/Envs/KES_ASSIST09/meta_data'
        dkt_file = f'{directory}/env_weights/ValBest.pt'
        # dkt_file = f'{directory}/env_weights/SelectedValBest.pt'
        if os.path.exists(dkt_file):
            self.DKTnet.load_state_dict(torch.load(dkt_file, map_location=self.device))
        self.scorer = KESASSIST09Scorer()

        self.action_space = ListSpace(self.item_list, seed=seed)  # 获得agent的action space

        # learners
        self.learners = KESASSIST09LeanerGroup(self.dataRec_path, seed=seed)  # learners有知识结构图和随机种子两个属性
        self._learner = None
        self._initial_score = None
        self.episode_start_time = time.time()
        self.episode_end_time = time.time()

        # fix learner
        # self._learner = next(self.learners)  # 构建learner（learning target、state、knowledge_structure）
        # self.update_learner_state()
        # self.fixed_learner = copy.deepcopy(self._learner)

