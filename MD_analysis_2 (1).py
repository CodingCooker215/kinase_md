import MDAnalysis as mda
import os
from MDAnalysis.analysis import align, rms, hbonds, rms, align
from MDAnalysis.analysis.bat import BAT
import pandas as pd
import mdtraj as md
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import argrelextrema
from MDAnalysis.coordinates.DCD import DCDWriter
import csv
from MDAnalysis.analysis import distances
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# ============================
# GLOBAL SETTINGS
# ============================

timestep_ns = 0.000002
report_interval = 25000

SSD_PATH = "/oscar/scratch/jhwang85/"
def ssd_file(filename):
    return os.path.join(SSD_PATH, filename)

# ============================
# GLOBAL VARIABLES (set per job)
# ============================

pdb = None
traj = None
reference = None
currname = None
trajnow = None
refer = None

# ============================
# ORIGINAL FUNCTIONS (UNCHANGED)
# ============================

def RMSD_visualizer_tot():
    n_frames = trajnow.n_frames
    steps = np.arange(n_frames) * report_interval
    times = steps * timestep_ns

    atom_indices = trajnow.topology.select("backbone")
    traj_aligned = trajnow.superpose(refer, atom_indices=atom_indices)
    rmsd_vals = md.rmsd(traj_aligned, refer, atom_indices=atom_indices, frame=0)

    minima_idx = argrelextrema(rmsd_vals, np.less)[0]
    print("Local minima indices:", minima_idx)

    plt.plot(times, rmsd_vals)
    plt.xlabel("Time (NS)")
    plt.ylabel("RMSD")
    plt.savefig(f"{currname}_rmsd.png")
    plt.close()

    csv_file = ssd_file(f"{currname}_rmsd.csv")
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Time_ns', 'RMSD_A'])
        for t, r in zip(times, rmsd_vals):
            writer.writerow([t, r])

def RMSD_visualizer(start_residue, end_residue):
    atom_indices = trajnow.topology.select(f"resid {start_residue} to {end_residue}")

    n_frames = trajnow.n_frames
    steps = np.arange(n_frames) * report_interval
    times = steps * timestep_ns

    traj_aligned = trajnow.superpose(refer, atom_indices=atom_indices)
    rmsd_vals = md.rmsd(traj_aligned, refer, atom_indices=atom_indices, frame=0)

    plt.plot(times, rmsd_vals)
    plt.xlabel("Time")
    plt.ylabel("RMSD")
    plt.savefig(f"{currname}_{start_residue}_{end_residue}.png")
    plt.close()

def distance_visualizer(res1, res2, selection):
    u = mda.Universe(ssd_file(pdb), ssd_file(traj))

    sel1 = u.select_atoms(f"resid {res1} and name CA")
    sel2 = u.select_atoms(f"resid {res2} and name CA")

    distances_list = []
    times = []

    for ts in u.trajectory:
        d = np.linalg.norm(sel1.center_of_mass() - sel2.center_of_mass())
        time_ns = ts.frame * report_interval * timestep_ns
        distances_list.append(d)
        times.append(time_ns)

    plt.plot(times, distances_list)
    plt.xlabel("Time")
    plt.ylabel("Distance")
    plt.savefig(f"{currname}_{res1}_{res2}.png")
    plt.close()

# ============================
# PARALLEL JOB RUNNER
# ============================

def run_job(job):
    try:
        global pdb, traj, reference, currname, trajnow, refer

        pdb = job["pdb"]
        traj = job["traj"]
        reference = job["reference"]
        currname = job["name"]

        print(f"Running: {currname}", flush=True)

        trajnow = md.load(ssd_file(traj), top=ssd_file(pdb))
        refer = md.load(ssd_file(reference), top=ssd_file(reference))

        RMSD_visualizer(142, 144)
        distance_visualizer(30, 49, 0)
        RMSD_visualizer(160, 180)

        return {
            "name": currname,
            "traj": traj,
            "reference": reference
        }

    except Exception as e:
        import traceback
        print(f"\nFAILED JOB: {job['name']}")
        traceback.print_exc()
        raise e

# ============================
# JOB DEFINITIONS
# ============================

jobs = [
    {
        "name": "t232a_94_vs_inactive_run2",
        "pdb": "t232a_94.pdb",
        "traj": "trajectory_t232a_94_run2.dcd",
        "reference": "t232d_3_007_1steq_r2.pdb"
    },
    {
        "name": "t232a_94_active_run2",
        "pdb": "t232a_94.pdb",
        "traj": "trajectory_t232a_94_run2.dcd",
        "reference": "wt_1steq_r2.pdb"
    }, 
    {
        "name": "t232a_94_self_run2",
        "pdb": "t232a_94.pdb",
        "traj": "trajectory_t232a_94_run2.dcd",
        "reference": "t232a_94_1steq_r2.pdb"
    }
]

# ============================
# PARALLEL EXECUTION
# ============================

def run_all_jobs(jobs):
    results = []

    with ProcessPoolExecutor(max_workers=1) as executor:
        futures = [executor.submit(run_job, job) for job in jobs]

        for future in as_completed(futures):
            results.append(future.result())

    return results

# ============================
# REPORT GENERATION
# ============================

def write_report(results):
    report_path = ssd_file("parallel_run_report.json")

    with open(report_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Report saved to {report_path}")

# ============================
# MAIN
# ============================

if __name__ == "__main__":
    results = run_all_jobs(jobs)
    write_report(results)
