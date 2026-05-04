import openmm_trial_script_2 as og
#changed from openmm_trial_script to 2
import md_sim_npt as sim
#path="/users/jhwang85/sim2/k215r_64128_r88.pdb"
#file_name="k215r_64128_r88"
#path="/users/jhwang85/aukb_wt_3264_r46_2008_t232ph.pdb"

#path="/users/jhwang85/aukb_wt_3264_r46_2_008_t232mphos_box.pdb"

#path="/users/jhwang85/sim2/AukB_k215r_t232d_64_128_19_11.pdb"
#file_name="AukB_k215r_t232d_64_128_19_11"



#path="/users/jhwang85/sim2/AukB_wt_3264_r46_2_008.pdb"
#file_name="test_test_test"
#path="/users/jhwang85/Aukb_wt_3264.pdb"
#file_name="aukb_wt_3264_r46_2_008"

#path="/users/jhwang85/AukB_t232a_5121024_94.pdb"

path="/oscar/scratch/jhwang85/k215r_64128_r88.pdb"
file_name="AurB_k215r_run1_trial_2"
resume=0
resNum=0
og.simulation(path, file_name, resume, resNum)
#og.simulation(path, file_name, 1, 2)
#sim.simulation(path, file_name, 0, 0)
