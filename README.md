# Code overview: YCOR terrain segmentation (ME52042)

Should any peices of code be missing please email sg2591@bath.ac.uk

## 1. Data preparation (run once, on a laptop)

| Script | What it does |
|---|---|
| `make_splits.py` | Leakage-aware split. Holds the park scene out as the unseen-scene test set; cuts every other scene into blocks of consecutive frames and merges blocks containing near-identical images; assigns blocks to training, validation and typical test by a seeded draw, re-drawn until each evaluation set holds at least five obstacle and five puddle images; removes a one-frame buffer at block edges next to training; runs the thumbnail-distance leakage check (strict and lenient near-copy counts). |
| `label_review.py` | Label-quality review. For every image, measures how many label-boundary pixels lie within 3 px of a strong image edge (top 15% of gradient) against the chance rate, and writes a 2x2 review panel (photo, label overlay, boundaries coloured by edge support, raw mask). Used for the boundary check and to find the lowest-scoring images. |
| `prepare_data.py` | Pre-processing. Renumbers the label palette to classes 0-7 with void as 255 (ignored), resizes photos (bilinear) and masks (nearest) to 512x272 for the FCN, keeps full-size masks for scoring, and writes the split lists and class statistics (`meta.json`). Run separately on the corrected and the original labels (`prepared` and `prepared_original`). |

Label correction itself was done with a separate interactive correction tool (not part of this set); its log is `cleaning_log.csv`.

## 2. FCN (Google Colab, T4 GPU)

| Script | What it does |
|---|---|
| `ycor_data.py` | PyTorch data loading for the FCN: reads the prepared images and masks, applies training-only augmentation (flip, 60-100% crop, +-5 deg rotation, +-30% brightness/contrast/saturation), ImageNet normalisation, median-frequency class weights capped at 10x, and the class-weighted cross-entropy loss with void ignored. |
| `ycor_train.py` | Shared training loop and metrics: confusion matrix, per-class IoU and mIoU (void never counted), SGD training with polynomial learning-rate decay and mixed precision, per-epoch validation saved to `history.csv` (including seconds per epoch), parameter counting. |
| `stage2_data_check.ipynb` | One-off check that loading, augmentation (photo and mask aligned), the loss and loading speed are correct before training. |
| `baseline_fcn.ipynb` | Trains torchvision's FCN-ResNet50 (ImageNet backbone, new 8-class head, fully fine-tuned) for 40 epochs, three seeds (`fcn_final_seed0-2`). |

## 3. SP-GNN (refered to in the coding stage as Model A)

| Script | What it does |
|---|---|
| `modelA_features.py` | Step 1, at full resolution: SLIC superpixels (600 requested, compactness 10); 25+ node features per superpixel (colour RGB/Lab mean and spread, position and size, Haar wavelet energies 3 scales x 3 directions, rotation-invariant uniform LBP histogram); majority-class label per superpixel; edges between superpixels that share a border; the superpixel accuracy ceiling (mIoU 0.90 on validation). |
| `modelA_deep.py` | Pretrained features for SP-GNN-R: frozen ImageNet ResNet-50 to layer3 (one 1,024-value vector per 16x16 patch) on the full-size photo, averaged over each superpixel, reduced to 64 by PCA fitted on training superpixels only (66% of variance kept). |
| `modelA_gnn.py` | Step 2: standardises features on training statistics, builds the message-passing network (linear 25->64, three layers of own state + neighbour mean with residual, LayerNorm, ReLU, dropout 0.2, linear 64->8; 27,336 parameters), the no-graph (MLP) variant, the size-weighted class-weighted loss, AdamW with cosine decay for 150 epochs, the three-epoch rolling selection of the kept epoch, flip augmentation (column feature mirrored), and logging of each experiment. Also contains the random-forest comparison (not reported). |
| `modelA_train.ipynb` | First training run of the SP-GNN and the ablations A1-A4 (no graph, texture variants). |
| `modelA_experiments.ipynb` | Development experiments one change at a time, three seeds each (E0 reference; E1 loss weighting; E2 aggregation; E3 per-image normalisation; E5 regularisation), the pretrained variants D1-D3, the three validation measures (`epoch_measures_summary.csv`) and the full-size FCN validation check. |

## 4. Analyses and final scoring

| Script | What it does |
|---|---|
| `jpeg_check.py` | JPEG sensitivity: fixes the superpixels of each validation image, re-saves the photo at quality 90/75/50, recomputes the features, and reports per-feature change relative to spread, correlation with the original, and smooth/rough separation (standardised difference). |
| `test_scoring.py` | Final test scoring, run once with a guard against re-running: each run's kept-epoch weights; checks every run reproduces its logged validation score before any test image is used; full-resolution scoring against corrected and original labels; eight-class, five-class and binary groupings; the 0.1% rule plus mIoU over all classes; saves all confusion matrices and `test_scores_summary.csv`. |
| `deploy_timing.py` | Size and speed: times every stage (superpixels, features, graph, network, assignment to pixels; ResNet features; FCN resize/network/enlarge) on 30 validation images after 3 warm-ups, median per image, on the T4 GPU and on one CPU thread. |

## 5. Figures

These are not included in the github as they are pretty self explanitory post processing plots, if you would like to see them please email sg2591@bath.ac.uk

| Script | Produces |
|---|---|
| `figure_predictions.py` | Example predictions: picks the test image whose SP-GNN mIoU (3-seed mean) is closest to each set's median and draws photo, labels and the three models' predictions. Panels re-laid out in MATLAB by `fig_examples.m`. |
| `export_figure_data.py` | Exports the validation curves (`epoch_curves.csv`), training times (`training_time.csv`) and the label-correction panels for images 293 and 765. |
| `fig_per_class.m` | Per-class test IoU bar chart (FCN, SP-GNN, SP-GNN-R). |
| `fig_epoch_curves.m` | Validation mIoU per epoch, mean over seeds with the seed range shaded. |
| `fig_label_correction.m` | Photo, original label, corrected label and changed pixels for one test image. |
| `fig_examples.m` | Example predictions figure. |
| `fig_spgnn_pipeline_body.tex`, `fig_spgnn_network_body.tex` | TikZ diagrams of the SP-GNN pipeline and network. |
