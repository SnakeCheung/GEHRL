# coding: utf-8

from collections import defaultdict
from longling.ML.toolkit.monitor import EMAValue, ConsoleProgressMonitor
import numpy as np
import os
from EduSim.utils import get_proj_path

STEP = 10
EPISODE = 20
SUMMARY = 30

str2level = {
    "step": STEP,
    "episode": EPISODE,
    "summary": SUMMARY,
}


def as_level(obj):
    if isinstance(obj, int):
        return_thing = obj
    else:
        return_thing = str2level[obj]
    return return_thing


def meta_train_eval(env_input_dict):
    agent = env_input_dict['agent']
    env = env_input_dict['env']
    max_steps = env_input_dict['max_steps']
    max_episode_num = env_input_dict['max_episode_num']
    n_step = env_input_dict['n_step']
    train = env_input_dict['train']
    logger = env_input_dict['logger']
    values = env_input_dict['values']
    level = env_input_dict['level']

    episode = 0
    level = as_level(level)

    rewards = []
    infos = []

    if values is None:
        values = {"Episode": EMAValue(["Reward"])}

    loop_length = int(0.9 * env_input_dict['max_episode_num'])
    loop = range(loop_length)
    logs_ = defaultdict(lambda: {})

    monitor = env_input_dict.get('monitor', None)
    if monitor is None:
        monitor = ConsoleProgressMonitor(
            indexes={"Episode": ["Reward"]},
            values=values,
            total=loop_length,
            player_type="episode"
        )

    for i in monitor(loop):  
        if max_episode_num is not None and episode >= max_episode_num:
            break
        
        # begin episode
        try:
            learner_profile = env.begin_episode()  
            agent.begin_episode(learner_profile)
            episode += 1

            if level <= as_level("episode"):
                logger.info("episode [%s]: %s" % (episode, env.render("log")))

        except StopIteration:  
            break

        step_ = 0
        logs_[i * 3][0] = step_

        # recommend and learn
        if n_step is True:
            assert max_steps is not None
            learning_path = agent.n_step(max_steps) 
            for observation, reward, done, info in env.n_step(learning_path):
                agent.observe(observation, reward, done, info)
                if done:
                    break
        else:
            learning_path = []
            if max_steps is not None:  
                for _ in range(max_steps):
                    try:
                        learning_item = agent.step()
                        learning_path.append(learning_item)
                    except StopIteration:
                        break
                    observation, reward, done, info = env.step(learning_item)
                    agent.observe(observation, reward, done, info)
                    if done:
                        break
            else:
                raise ValueError("max_steps should be set when n_step is False")
        
        observation, reward, done, info = env.end_episode()
        
        if not info:
            info = {}

        agent.end_episode(observation, reward, done, info)
        
        rewards.append(reward)
        infos.append(info)
        
        values["Episode"].update("Reward", reward)
        env.reset()

def train_eval(env_input_dict):
    max_episode_num = env_input_dict['max_episode_num']
    assert max_episode_num is not None, "infinity environment, max_episode_num should be set"

    meta_train_eval(env_input_dict=env_input_dict)