# coding: utf-8

from copy import deepcopy
import networkx as nx
import random
from EduSim.Envs.meta import Env
from tqdm import tqdm
from EduSim.Envs.agent_utils import get_proj_path

import numpy as np
from EduSim.Envs.KES.meta.Learner import LearnerGroup, Learner
from EduSim.Envs.shared.KSS_KES import episode_reward
from EduSim.spaces import ListSpace
from EduSim.Envs.deep_model import DKTnet
from longling import json_load, path_append, abs_current_dir
from .meta import KESScorer
import json
import torch
import time
from EduSim.Envs.meta import Item
from EduSim.Envs.agent_utils import *
import pickle
import matplotlib.pyplot as plt
import copy

__all__ = ["KESEnv"]


class KESEnv(Env):
    def __init__(self, dataRec_path, seed=None, cudaDevice=None):
        self.random_state = np.random.RandomState(seed)
        self.graph_embeddings = get_graph_embeddings('KES_junyi')
        # self.word2vec_model = Word2Vec.load(f'{get_proj_path()}/EduSim/Envs/meta_data/junyiwvModel.pt')
        self.dataRec_path = dataRec_path

        # 得到知识图的num_skills
        with open(f'{get_proj_path()}/data/dataProcess/junyi/graph_vertex.json') as f:
            # exercise-id的对应字典，存储 {exercise_str:id},length即为835
            ku_dict = json.load(f)

        # 获得知识图--junyi数据集自带的
        with open(f'{get_proj_path()}/data/dataProcess/junyi/prerequisite.json') as f:
            prerequisite_edges = json.load(f)
            self.knowledge_structure = nx.DiGraph()
            # add this line by lqy
            self.knowledge_structure.add_nodes_from(ku_dict.values())
            self.knowledge_structure.add_edges_from(prerequisite_edges)
            self._topo_order = list(nx.topological_sort(self.knowledge_structure))
            assert not list(nx.algorithms.simple_cycles(self.knowledge_structure)), "loop in DiGraph"
            # # 统计信息1
            # source_node = 305
            # new_dict = {v: k for k, v in ku_dict.items()}
            # print(f'{source_node}: {new_dict[source_node]}')
            # pre_nodes = list(nx.bfs_tree(self.knowledge_structure, source_node, reverse=True).nodes())
            # suc_nodes = list(nx.bfs_tree(self.knowledge_structure, source_node, reverse=False).nodes())
            # pre_graph = self.knowledge_structure.subgraph(pre_nodes)
            # suc_graph = self.knowledge_structure.subgraph(suc_nodes)
            # pre_topo_order = list(nx.topological_sort(pre_graph))
            # suc_topo_order = list(nx.topological_sort(suc_graph))
            # print(f'pre_nodes: {pre_topo_order}')
            # print(f'suc_nodes: {suc_topo_order}')
            # print(f'total pre num: {len(pre_nodes)}')
            # print(f'total suc num: {len(suc_nodes)}')
            # assert 0

            # 统计信息2
            # plt.figure(figsize=(100, 100))
            # pos = nx.spring_layout(self.knowledge_structure)
            # nx.draw(self.knowledge_structure, with_labels=True, font_color='b', node_color='r', font_size=15, node_size=100,
            #         pos=pos)
            # topo_order = list(nx.topological_sort(self.knowledge_structure))
            # print(topo_order)
            # plt.savefig(f'{get_proj_path()}/data/dataProcess/junyi/data/graphvVisual.jpg')
            # assert 0

            # 统计信息3
            # feasible actions
            self.feasible_action_flag = False
            log_file = f'{get_proj_path()}/EduSim/Envs/KES/meta_data/junyistatistic.txt'
            with open(log_file, 'r') as f:
                f_data_txt = f.readlines()
            item_counts = []
            hist_data = []
            for line in f_data_txt:
                pair = line.split(':')
                item_counts.append([int(pair[0]), int(pair[1])])
                if len(hist_data) < 835:
                    hist_data.append(int(pair[1]))
            abandon_items = [pair[0] for pair in item_counts if pair[1] < 100]
            self.feasible_actions = [i for i in range(835) if i not in abandon_items]
            # # 各个item出现次数的分布图
            # n1, bins1, patches1 = plt.hist(hist_data, bins=200, density=True, color='b', alpha=0.2)
            # a = np.sum(n1)
            # plt.plot(bins1[:-1], n1, '--')
            # plt.show()
            # assert 0

            # with open(f'{get_raw_data_path()}/junyi/data/student_log_kt_None', 'r', encoding='utf-8') as f:
            #     st_datatxt = f.readlines()
            # counts = [[i, 0] for i in range(835)]
            # log_file = f'{get_proj_path()}/EduSim/Envs/KES/meta_data/junyistatistic.txt'
            # for i in tqdm(range(len(st_datatxt)), desc='file processing: '):
            #     session = json.loads(st_datatxt[i])
            #     for j in session:
            #         item = j[0]
            #         counts[item][1] = counts[item][1] + 1
            # sort_counts = sorted(counts, key=lambda x: x[1])
            # with open(log_file, 'w') as f:
            #     for pair in sort_counts:
            #         line = f'{pair[0]}: {pair[1]} \n'
            #         f.write(line)
            # bar_data = [i[1] for i in counts]
            # x = range(len(bar_data))
            # plt.bar(x, height=bar_data)
            # # 显示横轴标签
            # plt.xlabel("Knowledge Item")
            # # 显示纵轴标签
            # plt.ylabel("Freq")
            # # 显示图标题
            # plt.title("Item-Freq")
            # plt.show()
            # assert 0

        # 获取知识图--自己构建的transition graph
        self.knowledge_structure = nx.DiGraph()
        with open(f"{get_proj_path()}/data/dataProcess/junyi/nxgraph.pkl", "rb") as file:
            self.knowledge_structure = pickle.loads(file.read())
        # 打印topo_order
        self._topo_order = list(nx.topological_sort(self.knowledge_structure))
        # print(self._topo_order)
        assert not list(nx.algorithms.simple_cycles(self.knowledge_structure)), "loop in DiGraph"

        # 设置item_base
        self.num_skills = len(ku_dict)
        self.max_sequence_length = 300
        self.feature_dim = 2 * self.num_skills
        self.embed_dim = 600  # from paper
        self.hidden_size = 900  # from paper
        self.item_list = [i for i in range(len(ku_dict))]
        self.learning_item_base = [Item(item_id=i, knowledge=i) for i in self.item_list]

        # DKTnet
        self.device = cudaDevice
        self.DKTnet = DKTnet(input_size=self.feature_dim,
                             emb_dim=self.embed_dim,
                             hidden_size=self.hidden_size,
                             num_skills=self.num_skills,
                             nlayers=2).to(self.device)
        directory = f'{get_proj_path()}/EduSim/Envs/KES/meta_data'
        dkt_file = f'{directory}/env_weights/ValBest.pt'
        # dkt_file = f'{directory}/env_weights/SelectedValBest.pt'
        if os.path.exists(dkt_file):
            self.DKTnet.load_state_dict(torch.load(dkt_file, map_location=self.device))
        self.scorer = KESScorer()
        self.action_space = ListSpace(self.item_list, seed=seed)  # 获得agent的action space

        # learners
        self.learners = LearnerGroup(self.dataRec_path, seed=seed)  # learners有知识结构图和随机种子两个属性
        self._learner = None
        self._initial_score = None
        self.episode_start_time = time.time()
        self.episode_end_time = time.time()
        self.type = 'KES_junyi'
        self.env_name = 'KESjunyi'

        # 测试
        # self._learner = next(self.learners)
        # learning_item = self.learning_item_base[537]
        # candidates = influence_control(
        #     self.knowledge_structure,
        #     self._learner._state,
        #     learning_item.knowledge,
        #     allow_shortcut=False,
        #     target=self._learner.target
        # )[0]
        # print(candidates)

        # fix learner
        # self.learners = LearnerGroup(f'{get_proj_path()}/data/dataProcess/junyi/data/dataRec', seed=seed)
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
            self._learner._state = torch.sigmoid(self.DKTnet(input_data).permute(1, 0, 2).squeeze(0)[sequence_length - 1])

    def begin_episode(self, *args, **kwargs):
        self._learner = next(self.learners)  # 构建learner（learning target、state、knowledge_structure）
        self.update_learner_state()
        self._initial_score = self._exam(self._learner)  # 测试learner初始的学习成绩
        while self._initial_score >= len(self._learner.target):
            self._learner = next(self.learners)  # 构建learner（learning target、state、knowledge_structure）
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
