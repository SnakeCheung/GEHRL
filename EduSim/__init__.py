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
from gym.envs.registration import register
from .Envs import KESASSIST09Env,KESASSIST12Env,KES
from .SimOS import train_eval
from .spaces import ListSpace
from .AbstractAgent import AbstractAgent
from .buffer import ReplayBuffer
from .deep_model import RnnEncoder, PolicyNet, ValueNet, PolicyNetWithOutterEncoder, ValueNetWithOutterEncoder, KTnet

register(
    id='KES-v1',
    entry_point='EduSim.Envs:KESASSIST09Env'
)

register(
    id='KES-v2',
    entry_point='EduSim.Envs:KESASSIST12Env'
)

register(
    id='KES-v3',
    entry_point='EduSim.Envs:KESASSIST15Env'
)

register(
    id='KES-v4',
    entry_point='EduSim.Envs:KESASSIST17Env'
)

register(
    id='KES-v5',
    entry_point='EduSim.Envs:KES'
)

register(
    id='KES-v6',
    entry_point='EduSim.Envs:KESmooccubeEnv'
)