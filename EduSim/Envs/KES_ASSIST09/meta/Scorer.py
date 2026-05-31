# -*- coding:utf-8 _*-

from EduSim.Envs.meta import TraitScorer
import random


class KESASSIST09Scorer(TraitScorer):
    def __init__(self):
        super(KESASSIST09Scorer, self).__init__()

    def response_function(self, user_trait, item_trait, *args, **kwargs):
        return 1 if user_trait[item_trait] >= 0.67 else 0

    def middle_response_function(self, user_trait, item_trait, *args, **kwargs):
        return 1 if random.random() <= user_trait[item_trait] else 0

