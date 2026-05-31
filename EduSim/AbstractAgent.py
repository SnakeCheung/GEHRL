# coding: utf-8
import copy
import time
import os
import numpy as np
import tqdm
import torch
from torch import nn

from EduSim.agents import HRL
from EduSim.buffer import ReplayBuffer
from EduSim.utils import get_feature_matrix, compute_dkt_loss, episode_reward_reshape, mds_concat
from EduSim.utils import get_proj_path
from EduSim.deep_model import KTnet, RnnEncoder


class AbstractAgent:
    def __init__(self, env, args):
        self.args = args
        self.env = env
        self.max_sequence_length = args['max_steps']
        self.action_space = env.action_space
        self.state_t = []
        self.no_target_state_t = torch.tensor([])
        self.rl_state_t = torch.tensor([])
        self.pre_log = None
        self.tmp_logs = []
        self.learner_profile = []
        self.learner_targets = []
        self.DKT_states = []
        self.episode_start_time = time.time()
        self.episode_end_time = time.time()
        self.args['cur_goal'] = -1
        self.args['pre_goal'] = -1
        self.args['cur_goal_count'] = 0
        self.pre_step_ks = []
        self.after_step_ks = []

        # 可更改的超参数
        self.action_dim = len(list(env.action_space))
        self.num_skills = self.action_dim
        self.DKT_input_dim = 2 * self.action_dim

        self.RNN_encoder_input_dim = 2 * self.action_dim
        self.RNN_encoder_output_dim = 4 * self.action_dim
        self.RL_input_dim = self.RNN_encoder_output_dim + self.action_dim

        self.learning_rate = self.args['learning_rate']
        self.batch_size = 16
        self.buffer_size = 1310720  # 65536*2 = 2^17
        self.gamma = 0.98  # 折扣因子
        self.epoch_num = 10
        self.target_update = 10  # 目标网络更新频率
        self.use_gpu = True
        self.begin_train_length = 1000
        self.KTnet_trian = True
        self.random_policy = False

        # 实验设置
        self.experiment_idx = args['experiment_idx']
        self.repeat_num = args['repeat_num']
        print(f'Current Experiment Index:{self.experiment_idx}_{self.repeat_num}')
        if self.env.env_name == 'KESassist15':
            self.log_dir_name = f'{get_proj_path()}/EduSim/Envs/KES_ASSIST15/Experiment_logs' \
                                f"/{self.args['agent']}/{self.args['agent']}_step{self.args['max_steps']}_max_episode_num{self.args['max_episode_num']}/"
        elif self.env.env_name == 'KESjunyi':
            self.log_dir_name = f'{get_proj_path()}/EduSim/Envs/KES/Experiment_logs' \
                                f"/{self.args['agent']}/{self.args['agent']}_step{self.args['max_steps']}_max_episode_num{self.args['max_episode_num']}/"
        elif self.env.env_name == 'KSS':
            self.log_dir_name = f'{get_proj_path()}/EduSim/Envs/KSS/Experiment_logs' \
                                f'/Experiment_{self.experiment_idx}/'
        elif self.env.env_name == 'KESassist09':
            self.log_dir_name = f'{get_proj_path()}/EduSim/Envs/KES_ASSIST09/Experiment_logs' \
                                f"/{self.args['agent']}/{self.args['agent']}_step{self.args['max_steps']}_max_episode_num{self.args['max_episode_num']}/"
        elif self.env.env_name == 'KESassist12':
            self.log_dir_name = f'{get_proj_path()}/EduSim/Envs/KES_ASSIST12/Experiment_logs' \
                                f"/{self.args['agent']}/{self.args['agent']}_step{self.args['max_steps']}_max_episode_num{self.args['max_episode_num']}/"
        elif self.env.env_name == 'KESassist17':
            self.log_dir_name = f'{get_proj_path()}/EduSim/Envs/KES_ASSIST17/Experiment_logs' \
                                f"/{self.args['agent']}/{self.args['agent']}_step{self.args['max_steps']}_max_episode_num{self.args['max_episode_num']}/"
        os.makedirs(self.log_dir_name, exist_ok=True)

        # KTnet设置
        self.embed_dim = 128
        self.DKT_hidden_size = 256
        self.hidden_size_1 = 128
        self.hidden_size_2 = 64
        self.hidden_size_3 = 32
        if self.env.env_name == 'KESassist09':
            self.num_skills = 123
            self.DKT_model_path = f'{get_proj_path()}/EduSim/Envs/KES_ASSIST09/meta_data/agent_weights/ValBest.pt'
            self.embed_dim = 64
            self.DKT_hidden_size = 128
        elif self.env.env_name == 'KESassist12':
            self.num_skills = 265
            self.DKT_model_path = f'{get_proj_path()}/EduSim/Envs/KES_ASSIST12/meta_data/agent_weights/ValBest.ckpt'
        elif self.env.env_name == 'KESassist15':
            self.num_skills = 100
            self.DKT_model_path = f'{get_proj_path()}/EduSim/Envs/KES_ASSIST15/meta_data/agent_weights/ValBest.ckpt'
        elif self.env.env_name == 'KESassist17':
            self.num_skills = 102
            self.DKT_model_path = f'{get_proj_path()}/EduSim/Envs/KES_ASSIST17/meta_data/agent_weights/ValBest.ckpt'
        elif self.env.env_name == 'KESjunyi':
            self.num_skills = 835
            self.DKT_model_path = f'{get_proj_path()}/EduSim/Envs/KES/meta_data/agent_weights/ValBest.pt'
            self.embed_dim = 600
            self.DKT_hidden_size = 900
        elif self.env.env_name == 'KESmooccube':
            self.num_skills = 436
            self.DKT_model_path = f'{get_proj_path()}/EduSim/Envs/KES_mooccube/meta_data/agent_weights/ValBest.ckpt'

        self.feature_dim = 2 * self.num_skills
        dkt_para_dict = {
            'input_size': self.DKT_input_dim,
            'emb_dim': self.embed_dim,
            'hidden_size': self.DKT_hidden_size,
            'num_skills': self.action_dim,
            'nlayers': 2,
            'dropout': 0.01,
        }
        self.KTnet = KTnet(dkt_para_dict)
        param_dict = torch.load(self.DKT_model_path, weights_only=False)
        self.KTnet.load_state_dict(param_dict, strict=False)

        # normal_rnnEncoder设置
        rnn_para_dict = {
            'input_size': self.RNN_encoder_input_dim,
            'emb_dim': self.embed_dim,
            'hidden_size': self.hidden_size_1,
            'num_skills': self.RNN_encoder_output_dim,
            'nlayers': 2,
            'dropout': 0.0,
            'out_activation': 'Tanh'
        }
        self.normal_rnnEncoder = RnnEncoder(rnn_para_dict)
        self.rnnEncoder = self.normal_rnnEncoder

        # Agent设置
        self.buffer_size = 1
        self.begin_train_length = 0
        self.epoch_num = 1
        c2 = 0.005
        hrl_para_dict = {
            'input_dim': self.RL_input_dim,
            'output_dim': self.action_dim,
            'hidden_dim1': self.hidden_size_1,
            'hidden_dim2': self.hidden_size_3,
            'env': self.env,
            'lr_big': self.learning_rate,
            'lr_lit': self.learning_rate,
            'gamma': self.gamma,
            'c2': c2,
            'RNN_encoder_output_dim': self.RNN_encoder_output_dim,
            'args': self.args,
            'outer_encoder': self.rnnEncoder,
        }

        self.agent = HRL(hrl_para_dict)
        self.KTnet_optimizer = torch.optim.Adam(self.KTnet.parameters(), lr=0.0001)

        # Buffer设置
        self.train_buffer = ReplayBuffer(self.buffer_size, episode_length=self.max_sequence_length)

    def begin_episode(self, learner_profile):
        # 一个新的episode的state_0  不用初始learner_profile的版本
        # 全局变量初始化
        self.args['step_count'] = 0
        self.args['steptime_state_saver'] = torch.tensor([], dtype=torch.float32)
        self.args['steptime_knowledge_state'] = torch.tensor([], dtype=torch.float32)
        self.args['steptime_next_state_saver'] = torch.tensor([], dtype=torch.float32)
        self.args['steptime_perfect_log_one_hot'] = torch.tensor([], dtype=torch.float32)
        self.args['learner_initial_logs'] = copy.deepcopy(self.env._learner._logs)
        self.args['episode_subgoals'] = []
        self.args['steptime_dkt_ks'] = torch.tensor([], dtype=torch.float32)
        self.args['cur_goal'] = -1
        self.args['pre_goal'] = -1
        self.args['cur_goal_count'] = 0
        self.args['current_rec_log'] = []
        self.args['repe_abandon_list'] = []
        self.args['item_count_dict'] = {}

        self.state_t = []
        self.learner_targets = list(learner_profile[0]['target'])
        self.learner_profile = learner_profile[0]['logs']
        self.rl_state_t = torch.tensor([], dtype=torch.float32)
        self.tmp_logs = []
        self.train_buffer.her_scores = []
        self.DKT_states = []
        self.agent.pre_learn_node = '-1'
        self.episode_start_time = time.time()

    def step(self):
        self.pre_step_ks = self.env._learner._state

        one_hot_data = get_feature_matrix(self.state_t,
                                          self.action_dim,
                                          self.RNN_encoder_input_dim)
        one_hot_data = one_hot_data.unsqueeze(0)

        cur_DKT_states = torch.sigmoid(self.KTnet(one_hot_data))[max(0, len(self.state_t) - 1), 0, :]
        self.args['steptime_dkt_ks'] = cur_DKT_states
        candidates = [i for i in range(self.action_dim)]

        if self.args['cur_goal'] == self.args['pre_goal']:
            self.args['cur_goal_count'] += 1
        else:
            self.args['pre_goal'] = self.args['cur_goal']
            self.args['cur_goal_count'] = 0

        # 获得做题记录编码，并输入RL模型
        input_data = get_feature_matrix(self.state_t, self.action_dim, self.RNN_encoder_input_dim)
        input_data = input_data.unsqueeze(0)  # 在0处增加一维，相当于batch_size = 1
        state_input_dict = {
            'states': input_data,
            'states_lengths_ids': torch.tensor([max(0, len(self.state_t) - 1)]),
            'targets': [self.learner_targets]
        }
        agent_step = self.agent.step(state_input_dict, candidates)

        if self.train_buffer.size() * self.max_sequence_length < self.begin_train_length or self.random_policy:
            item = np.random.randint(self.action_dim)
        else:
            item = int(agent_step)
        if self.env.env_name == 'KSS':
            item = str(item)
        return item

    def observe(self, observation, reward, done, info):
        self.after_step_ks = self.env._learner._state

        self.agent.pre_learn_node = observation[0]
        # state_t - > state_t+1
        state = copy.deepcopy(self.state_t)
        # 获取next_state
        self.state_t.append(list(observation))
        self.args['current_rec_log'].append(list(observation))
        next_state = copy.deepcopy(self.state_t)
        self.tmp_logs.append([state, observation[0], reward, next_state, done, self.args['cur_goal']])
        # 如果her，则agent.step()还需要记录现在leaner对所有item的得分情况
        if self.agent.name == 'HRL':
            # sub episode
            input_data = get_feature_matrix(self.state_t,
                                            self.action_dim,
                                            self.RNN_encoder_input_dim)
            input_data = input_data.unsqueeze(0)  # 在0处增加一维，相当于batch_size = 1
            DKT_states = torch.sigmoid(self.KTnet(input_data))[max(0, len(self.state_t) - 1), 0, :]
            self.args['steptime_dkt_ks'] = DKT_states.clone()
            observe_dict = {
                'observation': observation,
                'done': done,
                'input_data': input_data,
                'states_lengths_ids': torch.tensor([max(0, len(self.state_t) - 1)]),
                'targets': [self.learner_targets]
            }
            self.agent.observe(observe_dict)

        self.args['step_count'] += 1

    def end_episode(self, observation, reward, done, info):
        # self.tmp_logs[-1][4] = True  # 为了TD计算Qvalue和v（s）正确，需要done在episode结束时为True
        items = []
        answers = []
        for log in self.state_t:
            items.append(str(log[0]))
            answers.append(str(log[1]))
        num = [str(len(items))]
        self.pre_log = (num, items, answers)

        # 1. Reward 整理与 Buffer 入库 (保留 GEHRL 原版逻辑)
        episode_reward_reshape(self.tmp_logs, reward)
        for i, el in enumerate(self.tmp_logs):
            targets = copy.deepcopy(self.learner_targets)
            el[0] = {'state': copy.deepcopy(el[0]), 'targets': targets}
            el[3] = {'next_state': copy.deepcopy(el[3]), 'targets': targets}
            self.train_buffer.add(el[0], el[1], el[2], el[3], el[4], i)

        # 2. 基础日志信息写入 (融合 baseline 风格)
        file_name = str(self.repeat_num) + '.txt'
        # 初始化 args 中如果没有 episode_count，默认为 0
        if 'episode_count' not in self.args:
            self.args['episode_count'] = 0
            
        writing_mode = 'w' if self.args['episode_count'] == 0 else 'a'
        
        with open(self.log_dir_name + file_name, writing_mode) as f:
            lines = []
            if writing_mode == 'w':
                lines.append(f"{self.args}\n")
                if self.agent.name == 'HRL':
                    lines.append(f"{self.agent.model_settings}\n")
            
            lines.append(f"{items} {answers} \n")
            lines.append(f"reward:{reward}, target:{self.learner_targets}\n")
            
            if self.agent.name == 'HRL':
                lines.append(f"goals: {self.args.get('episode_subgoals', [])} \n episode_reward: {reward} \n")
            else:
                lines.append(f"episode_reward: {reward} \n")
                
            f.write("".join(lines))

        # 3. 模仿 Baseline 风格的“微观轨迹 (Trajectory)”写入
        episode_display = self.args['episode_count'] + 1
        trajectory_info = []
        for i, step_log in enumerate(self.tmp_logs):
            step_item = step_log[1]
            step_reward = step_log[2]
            # 防御性处理：防止 reward 还是 tensor 格式
            if torch.is_tensor(step_reward):
                step_reward = step_reward.item()
            trajectory_info.append(f"[Step {i+1} | Item: {step_item} | Reward: {step_reward:.4f}]")
        
        trajectory_str = " -> ".join(trajectory_info)

        with open(self.log_dir_name + file_name, 'a') as f:
            f.write(f"=== Episode {episode_display} ===\n")
            f.write(f"Trajectory: {trajectory_str}\n")
            f.write(f"Final Episode Reward: {reward}\n\n")

        # 4. 统计 episode time 和回合数
        self.args['episode_count'] += 1
        self.episode_end_time = time.time()

        # 5. 网络更新 (保留 GEHRL 原版逻辑)
        if (self.train_buffer.size() * self.max_sequence_length > self.begin_train_length and
                not self.random_policy):  # 当buffer数据数量超过一定值后，才进行网络训练
            for _ in range(self.epoch_num):
                b_s, b_a, b_r, b_ns, b_d = self.train_buffer.sample(self.batch_size)
                transition_dict = {'states': b_s, 'actions': b_a, 'next_states': b_ns, 'rewards': b_r, 'dones': b_d}
                self.update(transition_dict)

        # 6. 独立评估测试
        if self.args['episode_count'] == int(0.9 * self.args['max_episode_num']):
            # 创建保存目录
            save_path = f"{get_proj_path()}/EduSim/SavedAgents/{self.env.env_name}/{self.agent.name}"
            os.makedirs(save_path, exist_ok=True)
            
            # 保存网络权重
            torch.save({
                'model_state_dict': self.agent.state_dict(),
                'args': self.args,
            }, f"{save_path}/{self.agent.name}_{self.env.env_name}_step{self.args['max_steps']}.pth")

            self.TestAgent()
                

    def dkt_forward_fn(self, KTnet_states, batch_data_one_hot):
        dkt_loss = compute_dkt_loss(KTnet_states, batch_data_one_hot)
        return dkt_loss

    def update(self, transition_dict):
        # 构造输入，并给rnnEncoder

        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float32).view(-1, 1)


        # states encoding
        states = torch.tensor([], dtype=torch.float32)
        next_states = torch.tensor([], dtype=torch.float32)
        for i in range(len(transition_dict['states'])):
            states = mds_concat((states,
                                 get_feature_matrix(transition_dict['states'][i]['state'],
                                                    self.action_dim,
                                                    self.RNN_encoder_input_dim).unsqueeze(0)), 0)
            next_states = mds_concat((next_states,
                                      get_feature_matrix(transition_dict['next_states'][i]['next_state'],
                                                         self.action_dim,
                                                         self.RNN_encoder_input_dim).unsqueeze(0)), 0)
        # DKT train
        if self.KTnet_trian:
            self.KTnet_optimizer.zero_grad()
            batch_data_states = torch.tensor([], dtype=torch.float32)
            for i in range(len(transition_dict['states'])):
                batch_data_states = mds_concat((batch_data_states,
                                                get_feature_matrix(transition_dict['states'][i]['state'],
                                                                   self.action_dim,
                                                                   self.DKT_input_dim).unsqueeze(0)), 0)
            KTnet_states = self.KTnet(batch_data_states)
            batch_data_one_hot = torch.tensor([], dtype=torch.float32)
            for i in range(len(transition_dict['states'])):
                batch_data_one_hot = mds_concat((batch_data_one_hot,
                                                 get_feature_matrix(transition_dict['states'][i]['state'],
                                                                    self.action_dim,
                                                                    self.DKT_input_dim
                                                                    ).unsqueeze(0)), 0)

            dkt_loss = self.dkt_forward_fn(KTnet_states, batch_data_one_hot)
            
            # 加上 requires_grad 判断，防止出现序列长度小于等于1时丢失梯度的情况
            if dkt_loss.requires_grad:
                dkt_loss.backward()
                torch.nn.utils.clip_grad_value_(self.KTnet.parameters(), clip_value=self.args['grad_clip'])
                self.KTnet_optimizer.step()

        targets = [item['targets'] for item in transition_dict['states']]
        next_states_lengths_ids = torch.tensor([max(0, len(sequence['next_state']) - 1)
                                                    for sequence in transition_dict['next_states']])

        # 训练
        RL_next_states_dict = {
            'states': next_states,
            'states_lengths_ids': next_states_lengths_ids,
            'targets': targets
        }
        self.agent.learn(RL_next_states_dict, rewards)

    def n_step(self, max_steps: int):
        return [self.step() for _ in range(max_steps)]

    def TestAgent(self):
        print('Testing...')
        env = self.env
        test_learner_nums = [int(0.1 * self.args['max_episode_num'])]
        num_mean_rewards = []
        max_steps = self.args['max_steps']

        for test_num in test_learner_nums:
            rewards = []
            for i in tqdm.tqdm(range(test_num)):
                learner_profile = env.begin_episode()
                self.begin_episode(learner_profile)
                learning_path = []
                for j in range(max_steps):
                    learning_item = self.step()
                    learning_path.append(learning_item)

                    observation, reward, done, info = env.step(learning_item)
                    self.observe(observation, reward, done, info)
                    if done:
                        break
                observation, reward, done, info = env.end_episode()
                # agent.end_episode(observation, reward, done, info)
                env.reset()  # env._learner=None
                rewards.append(reward)

            mean_reward = np.mean(np.array(rewards))
            num_mean_rewards.append(mean_reward)
        num_mean_rewards = np.array(num_mean_rewards)  # [3]
        print(f'Agent test mean rewards on learner nums: {test_learner_nums} rewards: {num_mean_rewards}')

        test_path = f"{get_proj_path()}/EduSim/SavedAgents/{self.env.env_name}/{self.agent.name}/{self.agent.name}_{self.env.env_name}_step{self.args['max_steps']}_test_result.txt"
        with open(test_path, 'w') as f:
            result = (f"max_steps: {self.args['max_steps']} max_episode_num: {self.args['max_episode_num']} \n"
            f'Agent test mean rewards on learner nums: {test_learner_nums} rewards: {num_mean_rewards} \n')
            f.write(result)