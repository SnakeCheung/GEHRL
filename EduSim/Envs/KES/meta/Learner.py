import numpy as np
import random
import math

import networkx as nx
from EduSim.Envs.meta import MetaLearner, MetaInfinityLearnerGroup, MetaLearningModel, Item
import json
import copy
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

__all__ = ["Learner", "LearnerGroup"]


class Learner(MetaLearner):
    def __init__(self,
                 initial_log,
                 learning_target: set,
                 _id=None,
                 seed=None):
        super(Learner, self).__init__(user_id=_id)

        # 初始化learner的基本信息：state/target/knowledge_structure/logs
        self._target = learning_target
        self._logs = initial_log
        self._state = []
        self.random_state = np.random.RandomState(seed)

    def update_logs(self, logs):
        self._logs = logs

    @property
    def profile(self):
        return {
            "id": self.id,
            "logs": self._logs,
            "target": self.target
        }

    def learn(self, learning_item, score):
        self._logs.append([learning_item, score])

    @property
    def state(self):
        return self._state

    def response(self, test_item) -> ...:
        return self._state[test_item]

    @property
    def target(self):
        return self._target


class LearnerGroup(MetaInfinityLearnerGroup):
    def __init__(self, dataRec_path, seed=None):
        super().__init__()
        self.random_state = np.random.RandomState(seed)

        # 一次性读入并过滤
        with open(dataRec_path, 'r', encoding="utf-8") as f:
            data = f.readlines()

        self.data_all = []
        for line in data:
            session = json.loads(line)
            if len(set([log[0] for log in session])) < 20:
                continue
            self.data_all.append(session)

    def __next__(self):
        while True:
            session = self.data_all[self.random_state.randint(len(self.data_all))]

            learning_targets = set([
                step[0] for i, step in enumerate(session)
                if i >= 0.8 * len(session)
            ])

            if len(learning_targets) > 0:
                break

        initial_log = session[:int(len(session) * 0.6)]

        return Learner(
            initial_log=initial_log,
            learning_target=learning_targets,
        )
