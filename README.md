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
| `analysis/statistics_aidfuse.py` | statistical analyses of the revised paper from the stored predictions (see below) |
| `notebooks/` | Google Colab notebooks used for all experiments (see below) |
| `paper/` | scripts that built the tables and figures of the original submission from the result CSVs |

### Names used in the code vs. the paper

| Code | Paper |
|---|---|
| `A0` | benchmark augmentation |
| `A4` | standard augmentation (box-referenced stream) |
| `A4+U5` | body-referenced stream (`U5` = body reference) |
| `FUSE:S3@A4\|S3b@A4+U5` | **AidFuse-J** (on SAFER: `FUSE:S9@A4\|S9@A4+U5`) |
| `FUSE:S3@A4\|R1@A4+BONE\|S3b@A4+U5\|R1@A4+U5+BONE` | **AidFuse-JB** (four networks) |
| `FUSE:S3@A4\|R1@A4+BONE\|S3@A4#1\|R1@A4+BONE#1` | joint + bone, box frame, four networks: cost-matched control for AidFuse-JB |
| `A4+BONE`, `A4+U5+BONE` | bone stream in the box / body frame |
| `A4+DUAL` (+ `early`/`feat`/`att`) | single network receiving both frames |
| `A4+U5k2`, `…k4`, `…om`, `…of`, `…hip`, `…t1`, `…t5`, `…v1`, `…v5` | sensitivity variants of Eq. (2) |
| `FUSE:S3@A4\|S3@A4#1`, `FUSE:S3b@A4+U5\|S3b@A4+U5#1` | box + box and body + body ensembles (second member = next seed) |
| `QFUSE:...` | quality-weighted fusion (ablation) |
| `A4+OCC`, `A4+ASM`, `A4+MIX` | comparison methods |
| CS / CL / CG | cross-subject / cross-location / cross-group protocols of CARR |

## Experiments (notebooks)

Table and figure numbers refer to the revised manuscript and its Supplementary Material.

| Notebook | Paper |
|---|---|
| `MAA_S1_baselines` | A0 baselines (ST-GCN, ST-GCN++, CTR-GCN, PoseC3D): Table 3, Table 6, Fig. 2 |
| `MAA_S2_S8_S10_analisis` | pose quality (Fig. 2a, Table S2a), body proportions, cost (Table 6) |
| `MAA_S3_augmentasi`, `MAA_S3b_penyempurnaan`, `MAA_S3c_augmentasi_observasi` | A4, body reference, aid-specific simulations (Table S15) |
| `MAA_S4_ARC` | C1, C2 and OCC / ASM / MIX on CS and CG |
| `MAA_S6_CL` | A4 and body reference on CL |
| `MAA_S9_SAFER`, `MAA_S9b_SAFER`, `MAA_S9c_SAFER` | training on SAFER-Activities |
| `MAA_analisis_fusi` | AidFuse, ensembles and all paired tests on CARR (Tables 3 and 5, Table S14) |
| `MAA_S9_analisis_SAFER`, `MAA_S9_kontrol_ensemble` | AidFuse and ensembles on SAFER (Tables 3 and 5) |
| `MAA_S5_per_alat_bantu` | per aid type (Fig. S3) |

### Revision experiments (round 1)

| Notebook | Paper |
|---|---|
| `MAA_R0_cek_prasyarat` | inventory of existing runs and checkpoints |
| `MAA_R1_bone_sensitivitas_fusi` | bone streams and AidFuse-JB, sensitivity of Eq. (2), fusion rules and single-network fusion (Sections 5.8 and 5.9; Table 5; Tables S9–S12, S16, S22, S30, S31) |
| `MAA_R2_kumpulkan_hasil_lama` | collects predictions of all earlier runs for the statistical analyses (Table 4; Tables S2–S8, S13–S14, S23) |
| `MAA_R3_pose_box_deteksi` | RTMPose-m and automatically detected boxes (Section 5.10; Tables S17, S21, S33a) |
| `MAA_R4_frame_buram` | frames from the anonymized (blurred) release for the qualitative figure (Fig. 3) |
| `MAA_R5_benchmark_biaya` | end-to-end cost: pose estimation, normalization, networks, fusion; 1/3/5 persons; T4 and one CPU thread (Section 5.13; Table S18) |
| `MAA_R6_backbone_modern` | InfoGCN and SkateFormer with A4, body reference and AidFuse; InfoGCN is trained with cross-entropy only (Section 5.11; Tables S19, S33b) |
| `MAA_R8_waktu_AidFuseJB` | time of one, two and four networks (AidFuse-JB) in the same pipeline (Section 5.13; Table S18) |
| `MAA_R7_lintas_dataset` | cross-dataset transfer SAFER ⇄ CARR (Section 5.3; Tables S20, S33c) |
| `MAA_R9_karakterisasi_SAFER` | segments per class, subjects and durations of the SAFER training, validation and test sets; no training, CPU only (Section 3.1; Tables S1c, S1d) |

The notebooks are designed for Google Colab: open the same notebook in several sessions and use *Run all*; units of work are shared through lock files on Google Drive, and interrupted units resume from their checkpoint. Each notebook writes its own copy of the modules (`%%writefile`), exactly as used for the reported runs (including a comment in `u5_upper_norm` that calls three shoulder widths "about the box height"; the measured ratio is 5.6, see the paper). Notebook text is partly in Indonesian.

## Requirements and data

* Python 3.10+, PyTorch 2.x, NumPy, pandas, scikit-learn, matplotlib (`requirements.txt`); SciPy and statsmodels for `analysis/`.
* The CARR benchmark code (data loading, pose extraction and GCN models) from https://github.com/januaradip/CARR, commit `1193346`; the notebooks clone it automatically.
* CARR dataset: Harvard Dataverse, https://doi.org/10.7910/DVN/CY24UB (place it under `MyDrive/CARR`).
* SAFER-Activities: https://huggingface.co/datasets/SAFER-Activities/SAFER-Activities (CC BY-NC-SA 4.0; request access on Hugging Face).

## Statistical analyses

`analysis/statistics_aidfuse.py` recomputes the tests of the paper from per-video predictions; no training or GPU is needed. The predictions on CARR of all configurations used in these tests are in `analysis/predictions/` (class probabilities rounded to five decimals; unzip both archives into one folder). Access to SAFER-Activities is granted by its authors on request, so the predictions on SAFER are not redistributed here: they are written by the `MAA_S9*` and `MAA_R1` notebooks (`video_probs.npz`) and are available from the authors for users with access to the dataset. Without them, the script runs on CARR only (Holm over 9 instead of 12 tests).

```bash
for f in analysis/predictions/*.zip; do unzip -q "$f" -d runs; done
python analysis/statistics_aidfuse.py --runs runs --pose analysis/predictions/pose_quality_video.csv --out results
```

| Output | Analysis | Paper |
|---|---|---|
| `primary.csv` | 12 comparisons with A4 for AidFuse-J, AidFuse-JB and all controls of equal cost: paired bootstrap over videos (5,000 resamples), Holm–Bonferroni, hierarchical bootstrap over participants, sign test | Table 4; Tables S4, S16, S24, S28, S32 |
| `secondary_bh.csv` | comparison methods and single-frame configurations against A4, Benjamini–Hochberg | Table 3; Table S29 |
| `noninferiority.csv` | non-inferiority for subjects without aids, margins of 1, 2 and 5 points | Tables S6, S16, S27 |
| `control_JB.csv` | AidFuse-JB against four box-frame networks of equal cost | Table S22 |
| `regret.csv` | mean and maximum regret over 21 settings (without the learned fusion rules) | Table S12 |
| `levels.csv` | macro-F1 (mean and SD over seeds) of every configuration, protocol and subset | Tables 3 and 5; Tables S3, S9 |
| `average_difference.csv` | average difference over the 21 settings with bootstrap intervals (AidFuse-JB against four box-frame networks; body + body against AidFuse-J) | Section 5.8; Table S12 |
| `error_overlap.csv` | disagreement and error correlation of network pairs | Table S25 |
| `gee.csv` | logistic model of a correct prediction, clustered by participant, small-sample correction | Table S13 |

Bootstrap limits can differ from the paper by a few tenths of a point, and adjusted p-values depend on the number of tests that are corrected together (the paper corrects a larger family of secondary tests than this script). One result lies at its threshold: non-inferiority of AidFuse-JB on SAFER with CTR-GCN (lower bound −2.02 with 40,000 resamples, margin −2); the paper does not claim it. The primary set was fixed during the revision of the paper and is not a pre-registration. Fusion rules with learned weights are in `aidfuse/maa_rev.py`.

## Tables and figures of the original submission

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
