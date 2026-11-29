LIBERO-Spatial source demonstrations

Source: https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets
Suite: libero_spatial (10 task files, 50 demonstrations per task)
Source revision reported during download: f13aa24a3da8c43c7225569f28c562979fa0e35a
Expected total size: 6,237,050,764 bytes

spatial-manifest.json records source sizes and SHA-256 hashes.
inspection.json records verified hashes and the first demonstration schema per file.
Run from the workspace root:
  .venv-data/bin/python datasets/libero/inspect_dataset.py

The local .venv-data environment contains h5py for inspection, not the LIBERO
simulator or PointWorld training dependencies. CUDA training will run on Linux.

Observed source fields include actions, two RGB views, joint/end-effector/gripper
states, rewards, dones, and simulator states. Environment metadata and model XML
are stored as HDF5 attributes. Inspected samples lack depth images, explicit
camera calibration arrays, and tracked 3D scene-point trajectories.

These raw HDF5 demonstrations are NOT directly usable by PointWorld's WDS loader.
Next: validate simulator replay with matching LIBERO/robosuite versions; generate
metric depth, camera calibration, temporally corresponding scene-point trajectories
and robot-point trajectories; convert into PointWorld's training schema. Split by
whole demonstrations before creating overlapping clips to avoid data leakage.
