# k215r: /Volumes/Jason/Simulations/sim2/trial2/trajectory_k215r_r88_run2_trial_2.dcd
#####/Volumes/Jason/Simulations/k215r_64128_r88.pdb
# t232d: /Volumes/Jason/Simulations/sim2/trial2/trajectory_AurB_t232d_run1_trial_2.dcd /Volumes/Jason/Simulations/sim2/trial2/trajectory_AurB_t232d_run2_trial_2.dcd
#####/Volumes/Jason/Simulations/AurB_t232d_3_007.pdb
# k215r t232d: /Volumes/Jason/Simulations/sim2/trial2/trajectory_AurB_k215r_t232d_run1_trial_2.dcd /Volumes/Jason/Simulations/sim2/trial2/trajectory_AurB_k215r_t232d_run2_trial_2.dcd
#####/Volumes/Jason/Simulations/AukB_k215r_t232d_64_128_19_11.pdb
#t232a_94: /Volumes/Jason/Simulations/sim2/trial2/trajectory_AurB_t232a_94_run1_trial_2.dcd /Volumes/Jason/Simulations/sim2/trial2/trajectory_AurB_t232a_94_run2_trial_2.dcd
#####t232a_94.pdb 
#t232a_73: /Volumes/Jason/Simulations/sim2/trial2/trajectory_AurB_t232a_73_run1_trial_2.dcd /Volumes/Jason/Simulations/sim2/trial2/trajectory_AurB_t232a_73_run2_trial_2.dcd
#####/Volumes/Jason/Simulations/t232a_73.pdb
#wt: /Volumes/Jason/Simulations/sim2/trial2/trajectory_wt_3264_r46_run1_trial_2.dcd /Volumes/Jason/Simulations/sim2/trial2/trajectory_wt_3264_r46_run2_trial_2.dcd
#####/Volumes/Jason/Simulations/AukB_wt_3264_r46_2_008.pdb

import MDAnalysis as mda
from MDAnalysis.analysis import align, pca
from MDAnalysis import transformations
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
import mdtraj as md
from scipy.signal import argrelextrema
import csv
from MDAnalysis.analysis import distances
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

SSD_PATH = "/oscar/scratch/jhwang85/"
def ssd_file(f):
    return os.path.join(SSD_PATH, f)
reference = None
trajectory = None
name = None

jobs = [
    {
        "name": "t232d_r1t2",
        "reference": "AurB_t232d_3_007.pdb",
        "trajectory": "trial2/trajectory_AurB_t232d_run1_trial_2.dcd"
    },
    {
        "name": "t232d_r2t2",
        "reference": "AurB_t232d_3_007.pdb",
        "trajectory": "trial2/trajectory_AurB_t232d_run2_trial_2.dcd",
    }, 
    {
        "name": "k215r_t232d_r1t2",
        "reference": "AukB_k215r_t232d_64_128_19_11.pdb",
        "trajectory": "trial2/trajectory_AurB_k215r_t232d_run1_trial_2.dcd",
    }, 
    {
        "name": "k215r_t232d_r2t2",
        "reference": "AukB_k215r_t232d_64_128_19_11.pdb",
        "trajectory": "trial2/trajectory_AurB_k215r_t232d_run2_trial_2.dcd",
    }, 
    {
        "name": "t232a_73_r1t2",
        "reference": "t232a_73.pdb",
        "trajectory": "trial2/trajectory_AurB_t232a_73_run1_trial_2.dcd",
    }, 
    {
        "name": "t232a_73_r2t2",
        "reference": "t232a_73.pdb",
        "trajectory": "trial2/trajectory_AurB_t232a_73_run2_trial_2.dcd",
    }
]
#reference   = "t232a_94.pdb"
#trajectory1 = "trial2/trajectory_AurB_t232a_94_run1_trial_2.dcd"
#name = "t232a_r1t1"

def PCA_test(reference, trajectory, name):
	u = mda.Universe(
	    ssd_file(reference),
	    ssd_file(trajectory),
	)

	align.AlignTraj(u, u, select="protein and name CA", in_memory=True).run()

	ca_atoms = u.select_atoms("protein and name CA")

	pca_analysis = pca.PCA(u, select="protein and name CA", align=False, n_components=10)
	pca_analysis.run()

	variance_ratio = pca_analysis.results.variance / pca_analysis.results.variance.sum()
	cumvar         = np.cumsum(variance_ratio)

	fig, axes = plt.subplots(1, 2, figsize=(12, 4))

	axes[0].bar(range(1, len(variance_ratio) + 1), variance_ratio * 100, color="steelblue")
	axes[0].plot(range(1, len(cumvar) + 1), cumvar * 100, "r-o", markersize=4, label="Cumulative")
	axes[0].axhline(80, color="gray", linestyle="--", label="80% threshold")
	axes[0].set_xlabel("Principal Component")
	axes[0].set_ylabel("Explained Variance (%)")
	axes[0].set_title("Scree Plot")
	axes[0].legend()

	print("Variance explained by first 3 PCs:")
	for i, v in enumerate(variance_ratio[:3], 1):
	    print(f"  PC{i}: {v*100:.1f}%  (cumulative: {cumvar[i-1]*100:.1f}%)")

	transformed = pca_analysis.transform(ca_atoms, n_components=3)

	n_frames = transformed.shape[0]
	colors   = np.arange(n_frames)

	sc = axes[1].scatter(
	    transformed[:, 0], transformed[:, 1],
	    c=colors, cmap="viridis", s=5, alpha=0.7
	)
	plt.colorbar(sc, ax=axes[1], label="Frame")
	axes[1].set_xlabel(f"PC1 ({variance_ratio[0]*100:.1f}%)")
	axes[1].set_ylabel(f"PC2 ({variance_ratio[1]*100:.1f}%)")
	axes[1].set_title("PCA Projection (colored by time)")

	plt.tight_layout()
	plt.savefig(f"{name}.png")
	plt.show()
	

def run_job(job):
    try:
        global pdb, traj, reference, currname, trajnow, refer

        traj = job["trajectory"]
        reference = job["reference"]
        currname = job["name"]

        print(f"Running: {currname}", flush=True)

        PCA_test(reference, traj, currname)
        return {
            "name": currname,
            "trajectory": traj,
            "reference": reference
        }

    except Exception as e:
        import traceback
        print(f"\nFAILED JOB: {job['name']}")
        traceback.print_exc()
        raise e



def run_all_jobs(jobs):
    results = []

    with ProcessPoolExecutor(max_workers=1) as executor:
        futures = [executor.submit(run_job, job) for job in jobs]

        for future in as_completed(futures):
            results.append(future.result())

    return results

def write_report(results):
    report_path = ssd_file("parallel_run_report.json")

    with open(report_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Report saved to {report_path}")

if __name__ == "__main__":
    results = run_all_jobs(jobs)
    write_report(results)
