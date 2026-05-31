在data/dataProcess放入ASSIST15GraphEmbedding.npy、dataOff、dataRec、MyTransitionGraph.npy、nxgraph.pkl、prerequisite.json、student_log_kt_None
在EduSim/Envs放入环境文件和meta_data下放入envDKT.py生成的valBest.ckpt

运行
conda activate lprec
cd scripts
python runSim.py -s KESassist15 -m 20 --max_episode_num 5000