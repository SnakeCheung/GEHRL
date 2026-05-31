# -*- coding:utf-8 _*-


from EduSim.Envs.KES.meta.Learner import LearnerGroup as KESLearnerGroup
from EduSim.Envs.KES.meta.Learner import Learner
import numpy as np
import os
import copy
import random
import json


class KESASSIST09LeanerGroup(KESLearnerGroup):
    def __init__(self, dataRec_path, seed=None):
        super().__init__(dataRec_path, seed)
        self.data_path = dataRec_path
        self.random_state = np.random.RandomState(seed)
        self.data_all = []
        with open(dataRec_path, 'r') as f:
            data = f.readlines()
        for line in data:
            line = json.loads(line)
            kc_set_len = len(set([log[0] for log in line]))
            if kc_set_len < 5:
                continue
            self.data_all.append(line)

    def __next__(self):
        session = [[0,0]]
        learning_targets = set()
        while len(set([log[0] for log in session])) <= 4 or len(learning_targets) <= 1:
            index = self.random_state.randint(len(self.data_all))
            session = self.data_all[index]
            learning_targets = set([step[0] for i, step in enumerate(session) if i >= 0.8 * len(session)])
            # learning_target = set(self.random_state.choice(167, self.random_state.randint(3, 10)))

        initial_log = copy.deepcopy(session[:int(len(session) * 0.6)])
        return Learner(
            initial_log=initial_log,
            learning_target=learning_targets,
        )
