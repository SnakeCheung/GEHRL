# coding: utf-8



__all__ = ["extract_relations", "build_json_sequence"]

from longling import path_append
from .junyi import build_knowledge_graph
from .KnowledgeTracing import select_n_most_frequent_students
# 添加path以让命令行可以运行
import sys
import os
from EduSim.Envs.agent_utils import get_proj_path, get_raw_data_path

sys.path.append(os.path.dirname(sys.path[0]))  # 这里要改为你自己的项目的主目录


def extract_relations(src_root: str = "../raw_data/junyi/", tar_root: str = "../data/junyi/data/"):
    build_knowledge_graph(
        src_root, tar_root,
        ku_dict_path="graph_vertex.json",
        prerequisite_path="prerequisite.json",
        similarity_path="similarity.json",
        difficulty_path="difficulty.json",
    )


def build_json_sequence(src_root: str = "../raw_data/junyi/", tar_root: str = "../data/junyi/data/",
                        ku_dict_path: str = "../data/junyi/data/graph_vertex.json", n: int = 1000):
    select_n_most_frequent_students(
        path_append(src_root, "junyi_ProblemLog_for_PSLC.txt", to_str=True),
        path_append(tar_root, "student_log_kt_", to_str=True),
        ku_dict_path,
        n,
    )


if __name__ == "__main__":
    src_root = f'{get_raw_data_path()}/junyi/'
    tar_root = f'{get_proj_path()}/data/dataProcess/junyi/data/'
    # extract_relations(src_root=src_root, tar_root=tar_root)
    build_json_sequence(src_root=src_root, tar_root=tar_root, ku_dict_path=tar_root + 'graph_vertex.json', n=None)
