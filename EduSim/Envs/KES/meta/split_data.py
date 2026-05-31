import os
import sys
cur_path = os.path.abspath(os.path.dirname(__file__))
sys.path.append(cur_path[:cur_path.find('PKSD')] + 'PKSD')  # 这里要改为你自己的项目的主目录
import json
from longling import wf_open
from tqdm import tqdm
import random
from EduSim.Envs.agent_utils import get_proj_path, get_raw_data_path

data_path = f'{get_raw_data_path()}/junyi/data/student_log_kt_None'
with open(data_path, 'r', encoding="utf-8") as f:
    datatxt = f.readlines()

dataOff_path = f'{get_proj_path()}/data/dataProcess/junyi/data/dataOff'
dataRec_path = f'{get_proj_path()}/data/dataProcess/junyi/data/dataRec'

random.shuffle(datatxt)
with wf_open(dataOff_path) as wf1, wf_open(dataRec_path) as wf2:
    for i, line in tqdm(enumerate(datatxt), 'splitting...', total=len(datatxt)):
        session = json.loads(line)
        if i <= int(len(datatxt)/2):
            print(json.dumps(session), file=wf1)
        else:
            print(json.dumps(session), file=wf2)
