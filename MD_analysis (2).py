import MDAnalysis as mda
import mdtraj as md
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import csv

from scipy.signal import argrelextrema
from MDAnalysis.analysis import align, rms
from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis as HBA

BASE_PATH = "/oscar/scratch/jhwang85/"

def path(file):
    return os.path.join(BASE_PATH, file)

#pdb = path("t232a_73.pdb")
#traj = path("trajectory_t232a_73_resume_0_c1.dcd")
pdb=path("AukB_k215r_t232d_64_128_19_11.pdb")
traj=path("trajectory_AukB_k215r_t232d_64_128_19_11_c0.dcd")

currname = "k215r_t232d_npt_run1_average"

#u = mda.Universe(pdb, traj)

trajnow = md.load(traj, top=pdb)
#refer = md.load(reference)

def RMSF_visualizer_trial():
    print("RMSF")
    # Align to first frame instead of average structure
    align.AlignTraj(u, u, 
                    select='protein and resid 1:150 and backbone',
                    ref_frame=0).run()

    c_alphas = u.select_atoms('protein and resid 1:150 and name CA')
    u.trajectory.rewind()

    R = rms.RMSF(c_alphas).run()

    rmsf_values = R.results.rmsf
    residue_ids = c_alphas.resids

    plt.figure(figsize=(7,4))
    plt.plot(residue_ids, rmsf_values)
    plt.xlabel('Residue number')
    plt.ylabel('RMSF (Å)')

    plt.axvspan(142, 144, alpha=0.2, label='DFG')
    plt.axvspan(8, 13, alpha=0.2, label='G-loop')
    plt.axvspan(43, 53, alpha=0.2, label="αC helix")

    plt.legend()
    plt.tight_layout()

    outpng = f"{currname}_rmsf.png"
    plt.savefig(outpng, dpi=300)
    plt.close()

    df_to_save = pd.DataFrame({
        'Residue': residue_ids,
        'RMSF_Angstrom': rmsf_values
    })

    csv_path = f"{currname}_RMSF.csv"
    df_to_save.to_csv(csv_path, index=False)

    print("RMSF Done")
def RMSF_visualizer():
	print("RMSF")
	u = mda.Universe(pdb, traj)
	average = align.AverageStructure(u, u, select='protein and resid 1:250 and backbone', ref_frame=0).run()
	ref = average.results.universe
	align.AlignTraj(u, ref, select='protein and resid 1:250 and backbone', in_memory=True).run()
	c_alphas = u.select_atoms('protein and resid 1:250 and name CA')
	u.trajectory.rewind()
	#protein backbone and name CA
	R = rms.RMSF(c_alphas).run()
	rmsf_values = R.results.rmsf      # Å in MDAnalysis
	residue_ids = c_alphas.resids

	#normal: 142-144 for DFG; 8-13 for GL; 43-53 for aC
	plt.figure(figsize=(7,4))
	plt.plot(c_alphas.resids, R.results.rmsf)
	plt.xlabel('Residue number')
	plt.ylabel('RMSF (Å)')
	plt.axvspan(142, 144, alpha=0.2, label='DFG', color="lime")
	plt.axvspan(8, 13, alpha=0.2, label='G-loop', color="red")
	plt.axvspan(43, 53, alpha=0.2, label="αC helix", color="yellow")

	plt.legend()
	plt.tight_layout()

	outpng = f"{currname}_rmsf.png"
	plt.savefig(outpng, dpi=300)
	plt.close()
	csv_path = f"{currname}_RMSF.csv"

	df_to_save = pd.DataFrame({
		'Residue': residue_ids,
		'RMSF_Angstrom': rmsf_values
	})

	df_to_save.to_csv(csv_path, index=False)
	print("RMSF Done")
def RMSF_visualizer_cookies(chunk_size=100, stride=5):
    print("RMSF — chunked, memory-safe")

    # ── Pass 0: get topology info from just the first chunk ──────────────
    first_chunk = next(md.iterload(traj, top=pdb, chunk=1))
    ca_idx       = first_chunk.topology.select("name CA")
    backbone_idx = first_chunk.topology.select("backbone")
    n_ca         = len(ca_idx)
    ref_frame    = first_chunk  # align everything to frame 0

    # ── Pass 1: accumulate sum of positions to compute the mean ──────────
    pos_sum    = np.zeros((n_ca, 3), dtype=np.float64)
    n_frames   = 0

    for chunk in md.iterload(traj, top=pdb, chunk=chunk_size, stride=stride):
        chunk.superpose(ref_frame, atom_indices=backbone_idx)
        pos = chunk.xyz[:, ca_idx, :]   # (frames_in_chunk, n_ca, 3)  in nm
        pos_sum  += pos.sum(axis=0)
        n_frames += pos.shape[0]

    mean_pos = pos_sum / n_frames       # (n_ca, 3)
    print(f"  Pass 1 done — {n_frames} frames (stride={stride})")

    # ── Pass 2: accumulate sum of squared deviations ─────────────────────
    sq_dev_sum = np.zeros((n_ca,), dtype=np.float64)

    for chunk in md.iterload(traj, top=pdb, chunk=chunk_size, stride=stride):
        chunk.superpose(ref_frame, atom_indices=backbone_idx)
        pos = chunk.xyz[:, ca_idx, :]           # (F, n_ca, 3)
        diff = pos - mean_pos[np.newaxis, :, :] # (F, n_ca, 3)
        sq_dev_sum += (diff ** 2).sum(axis=-1).sum(axis=0)

    rmsf = np.sqrt(sq_dev_sum / n_frames) * 10  # nm → Å
    print("  Pass 2 done — RMSF computed")

    # ── Residue numbering (handle missing-resid PDBs) ────────────────────
    residue_ids = np.array([
        first_chunk.topology.atom(i).residue.resSeq for i in ca_idx
    ])
    if len(set(residue_ids)) == 1:
        print("  Warning: PDB missing resid info — using sequential index.")
        residue_ids = np.arange(1, n_ca + 1)

    # ── Plot ──────────────────────────────────────────────────────────────
    plt.figure(figsize=(7, 4))
    plt.plot(residue_ids, rmsf)
    plt.xlabel('Residue number')
    plt.ylabel('RMSF (Å)')
    plt.axvspan(142, 144, alpha=0.2, color="lime",   label='DFG')
    plt.axvspan(8,   13,  alpha=0.2, color="red",    label='G-loop')
    plt.axvspan(43,  53,  alpha=0.2, color="yellow", label='αC helix')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{currname}_rmsf.png", dpi=300)
    plt.close()

    # ── Save CSV ──────────────────────────────────────────────────────────
    pd.DataFrame({
        'Residue':       residue_ids,
        'RMSF_Angstrom': rmsf
    }).to_csv(f"{currname}_RMSF.csv", index=False)

    print("RMSF Done")
def RMSF_visualizer_cookie_average(chunk_size=100, stride=5):
    print("RMSF — chunked, memory-safe")

    # ── Bootstrap: topology + initial reference from frame 0 ─────────────
    first_chunk  = next(md.iterload(traj, top=pdb, chunk=1))
    ca_idx       = first_chunk.topology.select("name CA")
    backbone_idx = first_chunk.topology.select("backbone")
    n_ca         = len(ca_idx)
    n_atoms      = first_chunk.n_atoms
    frame0_ref   = first_chunk   # temporary reference for Pass 0 only

    # ── Pass 0: align to frame 0, accumulate mean of ALL atom positions ──
    # This produces the average structure, which becomes the true reference.
    pos_sum_all = np.zeros((n_atoms, 3), dtype=np.float64)
    n_frames    = 0

    for chunk in md.iterload(traj, top=pdb, chunk=chunk_size, stride=stride):
        chunk.superpose(frame0_ref, atom_indices=backbone_idx)
        pos_sum_all += chunk.xyz.sum(axis=0)   # sum over frames in chunk
        n_frames    += chunk.n_frames

    mean_xyz = pos_sum_all / n_frames           # (n_atoms, 3)  in nm

    # Build a single-frame mdtraj Trajectory representing the average structure
    avg_ref = md.Trajectory(
        xyz=mean_xyz[np.newaxis, :, :],
        topology=first_chunk.topology
    )
    print(f"  Pass 0 done — average structure built from {n_frames} frames (stride={stride})")

    # ── Pass 1: align to average structure, accumulate CA mean ───────────
    pos_sum_ca = np.zeros((n_ca, 3), dtype=np.float64)
    n_frames   = 0

    for chunk in md.iterload(traj, top=pdb, chunk=chunk_size, stride=stride):
        chunk.superpose(avg_ref, atom_indices=backbone_idx)
        pos         = chunk.xyz[:, ca_idx, :]
        pos_sum_ca += pos.sum(axis=0)
        n_frames   += chunk.n_frames

    mean_pos = pos_sum_ca / n_frames
    print(f"  Pass 1 done — {n_frames} frames (stride={stride})")

    # ── Pass 2: align to average structure, accumulate squared deviations ─
    sq_dev_sum = np.zeros((n_ca,), dtype=np.float64)

    for chunk in md.iterload(traj, top=pdb, chunk=chunk_size, stride=stride):
        chunk.superpose(avg_ref, atom_indices=backbone_idx)
        pos        = chunk.xyz[:, ca_idx, :]
        diff       = pos - mean_pos[np.newaxis, :, :]
        sq_dev_sum += (diff ** 2).sum(axis=-1).sum(axis=0)

    rmsf = np.sqrt(sq_dev_sum / n_frames) * 10   # nm → Å
    print("  Pass 2 done — RMSF computed")

    # ── Residue numbering ─────────────────────────────────────────────────
    residue_ids = np.array([
        first_chunk.topology.atom(i).residue.resSeq for i in ca_idx
    ])
    if len(set(residue_ids)) == 1:
        print("  Warning: PDB missing resid info — using sequential index.")
        residue_ids = np.arange(1, n_ca + 1)

    # ── Plot ──────────────────────────────────────────────────────────────
    plt.figure(figsize=(7, 4))
    plt.plot(residue_ids, rmsf)
    plt.xlabel('Residue number')
    plt.ylabel('RMSF (Å)')
    plt.axvspan(142, 144, alpha=0.2, color="lime",   label='DFG')
    plt.axvspan(8,   13,  alpha=0.2, color="red",    label='G-loop')
    plt.axvspan(43,  53,  alpha=0.2, color="yellow", label='αC helix')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{currname}_rmsf.png", dpi=300)
    plt.close()

    # ── Save CSV ──────────────────────────────────────────────────────────
    pd.DataFrame({
        'Residue':       residue_ids,
        'RMSF_Angstrom': rmsf
    }).to_csv(f"{currname}_RMSF.csv", index=False)

    print("RMSF Done")
#RMSF_visualizer_trial()
#RMSF_visualizer()

#RMSF_visualizer_cookies()
RMSF_visualizer_cookie_average()



