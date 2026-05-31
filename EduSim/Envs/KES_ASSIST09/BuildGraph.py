# -*- coding:utf-8 _*-
import os
import sys
cur_path = os.path.abspath(os.path.dirname(__file__))
sys.path.append(cur_path[:cur_path.find('PKSD')] + 'PKSD')  # 这里要改为你自己的项目的主目录
import numpy as np
import pandas as pd
import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, TensorDataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import networkx as nx
from tqdm import tqdm
import warnings
import matplotlib.pyplot as plt
import pickle
import json
from EduSim.Envs.agent_utils import get_proj_path, get_raw_data_path

warnings.filterwarnings('ignore')


# Graph-based Knowledge Tracing: Modeling Student Proficiency Using Graph Neural Network.
# For more information, please refer to https://dl.acm.org/doi/10.1145/3350546.3352513
# Author: jhljx
# Email: jhljx8918@gmail.com

def build_graph(base_data_path, graph_type, dkt_graph_path=None, model_type='GKT'):
    r"""
    Parameters:
        base_data_path: input file path of knowledge tracing data
        graph_type: the type of the concept graph
    Return:
        concept_num: the number of all concepts(or questions)
        graph: the static graph is graph type is in ['Dense', 'Transition', 'DKT'], otherwise graph is None
    NOTE: stole some code from https://github.com/lccasagrande/Deep-Knowledge-Tracing/blob/master/deepkt/data_util.py
    """
    concept_num = 167
    question_list = []
    answer_list = []
    seq_len_list = []
    session_num = 0

    data = np.load(base_data_path)
    # 1~167编号
    problem, skill_num, problem_num, y, skill, real_len = data['problem'], data['skill_num'], data['problem_num'], data['y'], data['skill'], data['real_len']
    # 共存储了3841个学生的做题记录，最长长度为200，共167个skill，一万多个problem，这里使用skill的记录
    data_all = []
    for i in range(skill.shape[0]):
        data_all.append([])
        for j in range(real_len[i]):
            data_all[i].append([int(skill[i, j]), int(y[i, j])])

    for index in tqdm(range(len(data_all)), 'Graph Constructing'):
        # 一行是一个二维list，每个元素是[exer_id, 0 or 1] exer_id(0,834)
        one_session_data = data_all[index]
        if len(set([log[0] for log in one_session_data])) < 5:
            continue
        question_list.append([el[0]-1 for el in one_session_data])
        answer_list.append([el[1] for el in one_session_data])
        seq_len_list.append(len(one_session_data))
        session_num += 1

    graph = None
    if model_type == 'GKT':
        if graph_type == 'Dense':
            graph = build_dense_graph(concept_num)
        elif graph_type == 'Transition':
            graph = build_transition_graph(question_list, seq_len_list, session_num, concept_num)
        elif graph_type == 'DKT':
            graph = build_dkt_graph(dkt_graph_path, concept_num)

    print(graph)
    torch.save(graph, f'{get_proj_path()}/data/dataProcess/ASSISTments2009/MyTrainsitionGraph.pth')


def build_transition_graph(question_list, seq_len_list, session_num, concept_num):
    graph = np.zeros((concept_num, concept_num))
    for i in tqdm(range(session_num), 'trainsition constructing'):
        questions = question_list[i]
        seq_len = seq_len_list[i]
        for j in range(seq_len - 1):
            pre = questions[j]
            next = questions[j + 1]
            graph[pre, next] += 1
    np.fill_diagonal(graph, 0)
    # row normalization
    rowsum = np.array(graph.sum(1))

    def inv(x):
        if x == 0:
            return x
        return 1. / x

    inv_func = np.vectorize(inv)
    r_inv = inv_func(rowsum).flatten()
    r_mat_inv = np.diag(r_inv)
    graph = r_mat_inv.dot(graph)
    # covert to tensor
    graph = torch.from_numpy(graph).float()
    return graph


def build_dkt_graph(file_path, concept_num):
    graph = np.loadtxt(file_path)
    assert graph.shape[0] == concept_num and graph.shape[1] == concept_num
    graph = torch.from_numpy(graph).float()
    return graph


def build_dense_graph(node_num):
    graph = 1. / (node_num - 1) * np.ones((node_num, node_num))
    np.fill_diagonal(graph, 0)
    graph = torch.from_numpy(graph).float()
    return graph


if __name__ == '__main__':
    base_data_path = f'{get_raw_data_path()}/ASSISTments2009/assist09.npz'
    build_graph(base_data_path, 'Transition')

    graph = torch.load(f'{get_proj_path()}/data/dataProcess/ASSISTments2009/MyTrainsitionGraph.pth')
    print(torch.min(graph))  # 0.0
    print(torch.max(graph))  # 1.
    print(torch.mean(graph))  # 0.0048
    # saved_graph = graph.numpy()
    # np.savetxt(f'{get_proj_path()}/data/dataProcess/ASSISTments2009/graph.csv', saved_graph, delimiter=',')

    knowledge_structure = nx.DiGraph()
    ones = torch.ones(graph.size())
    zeros = torch.zeros(graph.size())
    bina_graph = torch.where(torch.tensor(graph > 0.06), ones, zeros)
    prerequisite_edges = []
    for i in range(bina_graph.size(0)):
        for j in range(bina_graph.size(1)):
            if bina_graph[i, j] == 1:
                if [j, i] in prerequisite_edges:
                    if graph[i, j] > graph[j, i]:
                        prerequisite_edges.append([i, j])
                        prerequisite_edges.remove([j, i])
                    else:
                        continue
                else:
                    prerequisite_edges.append([i, j])
    knowledge_structure.add_nodes_from([i for i in range(167)])
    knowledge_structure.add_edges_from(prerequisite_edges)

    # 去除环
    for cycle in tqdm(list(nx.algorithms.simple_cycles(knowledge_structure)), 'cycle removed'):
        cycle_edges = []
        for i in range(len(cycle) - 1):
            cycle_edges.append([cycle[i], cycle[i + 1], graph[cycle[i], cycle[i + 1]]])
        cycle_edges.append([cycle[len(cycle) - 1], cycle[0], graph[cycle[len(cycle) - 1], cycle[0]]])

        sorted_cycle_edges = sorted(cycle_edges, key=lambda x: x[2])
        if [sorted_cycle_edges[0][0], sorted_cycle_edges[0][1]] in prerequisite_edges:
            prerequisite_edges.remove([sorted_cycle_edges[0][0], sorted_cycle_edges[0][1]])
    # 去除环之后的图
    knowledge_structure = nx.DiGraph()
    knowledge_structure.add_nodes_from([i for i in range(167)])
    knowledge_structure.add_edges_from(prerequisite_edges)
    print(f'edge_num:{len(prerequisite_edges)}')
    with open(f"{get_proj_path()}/data/dataProcess/ASSISTments2009/nxgraph.pkl", "wb") as file:
        str = pickle.dumps(knowledge_structure)
        file.write(str)

    # plt.figure(figsize=(30, 30))
    # pos = nx.spring_layout(knowledge_structure)
    # nx.draw(knowledge_structure, with_labels=True, font_color='b', node_color='r', font_size=12, node_size=40, pos=pos)
    # plt.savefig(f'{get_proj_path()}/data/dataProcess/ASSISTments2009/graphvVisual.jpg')
    # 打印topo_order
    _topo_order = list(nx.topological_sort(knowledge_structure))
    print(_topo_order)
    assert not list(nx.algorithms.simple_cycles(knowledge_structure)), "loop in DiGraph"

