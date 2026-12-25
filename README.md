# AidFuse: Box–Body Dual-Reference Skeleton Fusion for Mobility-Aid Users

Code for the paper *"AidFuse: Box–Body Dual-Reference Skeleton Fusion for Robust Activity Recognition of Mobility-Aid Users in Retail Surveillance"* (J. A. Putra, N. Suciati, C. Fatichah).

AidFuse trains one skeleton network per stream type and reference frame, with the same backbone: **box-referenced** skeletons (joints normalized by the person box) and **body-referenced** skeletons (origin at the mid-shoulder, unit = 3 × median shoulder width). At test time the class probabilities of all streams are averaged with equal weights. **AidFuse-J** fuses the two joint streams; **AidFuse-JB** fuses joint and bone streams in both frames (four networks).

## Repository layout

| Path | Content |
|---|---|
| `aidfuse/maa.py` | data windows, training/evaluation units, paired bootstrap (`compare`), fusion (`FUSE`, `QFUSE`), per-aid-type analysis |
| `aidfuse/augs.py` | augmentations: A1–A4 (standard), U1–U4 / O1–O3 (aid-specific simulations), OCC, ASM, MIX (re-implemented comparison methods), body reference `u5_upper_norm`, variants C1/C2 |
| `aidfuse/maa_safer.py` | SAFER-Activities conversion, protocols and evaluation |
| `aidfuse/maa_analysis.py` | pose-quality and body-proportion analyses |
| `aidfuse/maa_rev.py` | revision analyses: fusion rules (`W##`, `CFUSE`, `LFUSE`, `STACK`), validation probabilities, SAFER comparison |
| `aidfuse/maa_ext.py` | wrappers for InfoGCN and SkateFormer (official code) on COCO-17 |
| `aidfuse/maa_pose.py` | RTMPose-m extraction and detected boxes (YOLOv8m-Pose + ByteTrack) |
| `aidfuse/maa_xd.py` | cross-dataset transfer SAFER ⇄ CARR (fine-tuning from existing checkpoints) |
| `notebooks/` | Google Colab notebooks used for all experiments (see below) |
| `paper/` | scripts that rebuild the tables and figures of the paper from the result CSVs |

### Names used in the code vs. the paper

| Code | Paper |
|---|---|
| `A0` | benchmark augmentation |
| `A4` | standard augmentation (box-referenced stream) |
| `A4+U5` | body-referenced stream (`U5` = body reference) |
| `FUSE:S3@A4\|S3b@A4+U5` | **AidFuse-J** (on SAFER: `FUSE:S9@A4\|S9@A4+U5`) |
| `FUSE:S3@A4\|R1@A4+BONE\|S3b@A4+U5\|R1@A4+U5+BONE` | **AidFuse-JB** (four streams) |
| `A4+BONE`, `A4+U5+BONE` | bone stream in the box / body frame |
| `A4+DUAL` (+ `early`/`feat`/`att`) | single network receiving both frames |
| `A4+U5k2`, `…k4`, `…om`, `…of`, `…hip`, `…t1`, `…t5`, `…v1`, `…v5` | sensitivity variants of Eq. (2) |
| `FUSE:S3@A4\|S3@A4#1`, `FUSE:S3b@A4+U5\|S3b@A4+U5#1` | box + box and body + body ensembles (second member = next seed) |
| `QFUSE:...` | quality-weighted fusion (ablation) |
| `A4+OCC`, `A4+ASM`, `A4+MIX` | comparison methods |
| CS / CL / CG | cross-subject / cross-location / cross-group protocols of CARR |

## Experiments (notebooks)

| Notebook | Paper |
|---|---|
| `MAA_S1_baselines` | A0 baselines (ST-GCN, ST-GCN++, CTR-GCN, PoseC3D), Fig. 1b |
| `MAA_S2_S8_S10_analisis` | pose quality (Fig. 1a), body proportions, cost (Table 7) |
| `MAA_S3_augmentasi`, `MAA_S3b_penyempurnaan`, `MAA_S3c_augmentasi_observasi` | A4, body reference, aid-specific simulations (Table 6) |
| `MAA_S4_ARC` | C1, C2 and OCC / ASM / MIX on CS and CG |
| `MAA_S6_CL` | A4 and body reference on CL |
| `MAA_S9_SAFER`, `MAA_S9b_SAFER`, `MAA_S9c_SAFER` | training on SAFER-Activities |
| `MAA_analisis_fusi` | AidFuse, ensembles and all paired tests on CARR (Tables 2, 4, 5) |
| `MAA_S9_analisis_SAFER`, `MAA_S9_kontrol_ensemble` | AidFuse and ensembles on SAFER (Table 3) |
| `MAA_S5_per_alat_bantu` | per aid type (Fig. 3) |

### Revision experiments (round 1)

| Notebook | Paper |
|---|---|
| `MAA_R0_cek_prasyarat` | inventory of existing runs and checkpoints |
| `MAA_R1_bone_sensitivitas_fusi` | bone streams and AidFuse-JB, sensitivity of Eq. (2), fusion rules and single-network fusion (Sections on fusion and sensitivity; Supplementary Tables S9–S12, S16) |
| `MAA_R2_kumpulkan_hasil_lama` | collects predictions of all earlier runs for the statistical analyses (Supplementary Tables S3–S8, S13–S14) |
| `MAA_R3_pose_box_deteksi` | RTMPose-m and automatically detected boxes (Section on robustness to the pose estimator) |
| `MAA_R4_frame_buram` | frames from the anonymized (blurred) release for the qualitative figure |
| `MAA_R5_benchmark_biaya` | end-to-end cost: pose estimation, normalization, networks, fusion; 1/3/5 persons; T4 and one CPU thread |
| `MAA_R6_backbone_modern` | InfoGCN and SkateFormer with A4, body reference and AidFuse |
| `MAA_R7_lintas_dataset` | cross-dataset transfer SAFER ⇄ CARR |

The notebooks are designed for Google Colab: open the same notebook in several sessions and use *Run all*; units of work are shared through lock files on Google Drive, and interrupted units resume from their checkpoint. Each notebook writes its own copy of the modules (`%%writefile`), exactly as used for the reported runs. Notebook text is partly in Indonesian.

## Requirements and data

* Python 3.10+, PyTorch 2.x, NumPy, pandas, scikit-learn, matplotlib (`requirements.txt`).
* The CARR benchmark code (data loading, pose extraction and GCN models) from https://github.com/januaradip/CARR, commit `1193346`; the notebooks clone it automatically.
* CARR dataset: Harvard Dataverse, https://doi.org/10.7910/DVN/CY24UB (place it under `MyDrive/CARR`).
* SAFER-Activities: https://huggingface.co/datasets/SAFER-Activities/SAFER-Activities (CC BY-NC-SA 4.0; request access on Hugging Face).

## Reproducing the tables and figures

```bash
cd paper
RESULTS=/path/to/MyDrive/CARR/maa/results python build_data.py   # -> data.json
python make_tables.py                                            # -> tab_*.tex
RESULTS=/path/to/MyDrive/CARR/maa/results python figs.py         # -> fig/
```

## Citation

Please cite the paper and the CARR dataset (doi:10.7910/DVN/CY24UB) if you use this code. If you use the SAFER-Activities experiments, also cite:

> Lamsal D, Wickramatilake P, Moonrinta J, Ekpanyapong M, Dailey MN. SAFER-Activities: A dataset for smart assessment of fall events and routine activities. arXiv:2609.08038, 2026.

## License

MIT (code). The datasets keep their own licenses.
