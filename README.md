# Breast Cancer Detection from Ultrasound Images

[![CI](https://github.com/neajaw/breast-cancer-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/neajaw/breast-cancer-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A deep-learning pipeline that classifies breast ultrasound images as **benign**, **malignant** or **normal**,
and shows **where** the model looked with Grad-CAM heatmaps. It uses transfer learning from
ImageNet-pretrained CNNs (EfficientNet, ResNet, DenseNet, ConvNeXt), deals with class imbalance, and reports
clinically meaningful metrics: **sensitivity, specificity and ROC-AUC**, not just accuracy.

> ⚠️ **Research and educational project only.** This is not a medical device and must not be used for
> diagnosis or treatment decisions.

<p align="center">
  <img src="docs/images/gradcam_example.png" width="800" alt="Grad-CAM heatmaps on malignant test images">
  <br><sub>Grad-CAM on malignant test images: the model's attention (red) falls on the lesion.</sub>
</p>

**Test-set results (EfficientNet-B0, BUSI, 118 held-out images):** macro ROC-AUC **0.956** · accuracy **84.7%** ·
malignant specificity **93.0%** · malignant sensitivity **71.9%**

---

## Highlights

- **Transfer learning** with 6 interchangeable backbones, chosen in one line of YAML
- **Class imbalance handling**: class-weighted loss or a weighted sampler
- **Medical-image-aware augmentation**: mild geometric and intensity changes that keep lesion texture intact
- **Clinical metrics**: malignant-vs-rest sensitivity, specificity, PPV and AUC, plus macro AUC and balanced accuracy
- **Explainability**: Grad-CAM implemented from scratch (no extra library)
- **Reproducible**: fixed seeds, saved configs, per-epoch CSV logs, early stopping on validation AUC
- **Interactive demo**: Gradio web app (image in → prediction + heatmap out)
- **Tested**: pytest end-to-end tests on synthetic data, run on every push through GitHub Actions

## Dataset

**BUSI: Breast Ultrasound Images Dataset** (Al-Dhabyani et al., 2020). It contains 780 ultrasound images from
600 women aged 25–75, in three classes: benign (437), malignant (210) and normal (133). It also includes
lesion masks, which this project does not use.

1. Download it from Kaggle: <https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset>
2. Unzip it to `data/raw/Dataset_BUSI_with_GT/`
3. Download `dataset_comment_list.csv`, the published list of BUSI duplicates, from
   <https://doi.org/10.17632/k8t3gnx9h6.1> (Pawłowska et al., CC BY 4.0)
4. Remove duplicates and create stratified train / val / test splits (70 / 15 / 15):

```bash
python scripts/prepare_busi.py --raw data/raw/Dataset_BUSI_with_GT --out data/processed --duplicates-csv dataset_comment_list.csv
# or a binary task (malignant vs non-malignant):
python scripts/prepare_busi.py --raw data/raw/Dataset_BUSI_with_GT --out data/processed --duplicates-csv dataset_comment_list.csv --binary
```

The script keeps one image from each group of duplicates, drops images that appear under two different labels, and
lists everything it removed in `data/processed/removed_images.csv`. Without the CSV it still finds near-identical
copies, but it can miss cropped or rescaled ones. Add `--keep-duplicates` to get the split used for the results below.

**Other datasets:** any dataset arranged as `<root>/{train,val,test}/<class_name>/*.png` works without code
changes, for example **BreakHis** (histopathology, benign vs malignant) or **CBIS-DDSM** (mammography).
Set `data.root` and `data.positive_class` in the config.

## Quick start

```bash
git clone https://github.com/neajaw/breast-cancer-detection.git
cd breast-cancer-detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[app,dev]"
```

**Train**

```bash
python -m bcd.train --config configs/busi_efficientnet.yaml
# quick overrides:
python -m bcd.train --config configs/busi_efficientnet.yaml --model resnet50 --epochs 20
```

**Evaluate on the held-out test set** (writes `metrics_test.json`, a confusion matrix and ROC curves)

```bash
python -m bcd.evaluate --checkpoint outputs/busi_efficientnet/best.pt
```

**Predict and explain**

```bash
python -m bcd.predict --checkpoint outputs/busi_efficientnet/best.pt --input path/to/image.png --gradcam
python -m bcd.predict --checkpoint outputs/busi_efficientnet/best.pt --input path/to/folder/ --gradcam
```

**Web demo**

```bash
python app/app.py --checkpoint outputs/busi_efficientnet/best.pt
```

**No GPU?** Open `notebooks/train_on_colab.ipynb` in Google Colab and train on a free GPU.

## Results

EfficientNet-B0 trained on BUSI, evaluated once on the held-out test split (118 images: 66 benign,
32 malignant, 20 normal; made before duplicate removal was added), with flip test-time augmentation. Training stopped early at epoch 26; the best
checkpoint (by validation AUC) came from epoch 19. Training took about 4 minutes on a Colab T4 GPU.
Raw numbers are in [`results/busi_efficientnet/`](results/busi_efficientnet/).

| Model | Accuracy | Balanced Acc. | Macro F1 | Macro AUC | Malignant AUC | Sensitivity (malignant) | Specificity (malignant) | PPV (malignant) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| EfficientNet-B0 | 84.7% | 82.6% | 0.836 | **0.956** | 0.936 | 71.9% | 93.0% | 79.3% |

<p align="center">
  <img src="docs/images/confusion_matrix_test.png" width="360" alt="confusion matrix">
  <img src="docs/images/roc_test.png" width="360" alt="ROC curves">
</p>
<p align="center">
  <img src="docs/images/training_curves.png" width="760" alt="training curves">
</p>

**What the results show**

- **The model ranks cases well.** Per-class AUCs are 0.94 (benign), 0.94 (malignant) and 0.99 (normal).
- **Its main error is calling malignant lesions benign.** 9 of the 32 malignant test images were predicted
  benign, so sensitivity (71.9%) is clearly lower than specificity (93.0%). For a screening tool this is the
  error that matters most. Sensitivity was 87.5% on the validation set, which shows how much a small test
  set (32 malignant cases) can move this number.
- **No malignant image was called normal.** Of the 20 normal images, 17 were correct,
  1 was called benign and 2 malignant.
- **Grad-CAM checks out:** on the malignant test images, the heatmaps sit on the lesion rather than on
  text labels or the image border.

**Next steps to improve sensitivity:** lower the decision threshold for "malignant" (the ROC curve shows
about 90% sensitivity is reachable at about a 10% false-positive rate), report 5-fold cross-validation for
steadier estimates, and compare against a ResNet-50 baseline (`configs/busi_resnet50.yaml`).

## Method

| Step | Choice | Why |
|---|---|---|
| Input | Grayscale → 3-channel, 224×224, ImageNet normalisation | Lets you reuse ImageNet-pretrained weights |
| Augmentation | Random resized crop (80–100%), horizontal flip, ±10° rotation, mild brightness/contrast | Adds variety without destroying lesion shape or echo texture |
| Backbone | EfficientNet-B0 (default), with a new dropout + linear head | Strong accuracy for its size on small medical datasets |
| Imbalance | Inverse-frequency class weights in cross-entropy (+ label smoothing 0.05) | Malignant cases are under-represented |
| Optimisation | AdamW, cosine learning-rate decay, mixed precision on GPU | Stable fine-tuning |
| Model selection | Best validation macro AUC, early stopping (patience 7) | AUC doesn't depend on a decision threshold |
| Inference | Horizontal-flip test-time augmentation | Small, cheap robustness gain |
| Explainability | Grad-CAM on the last convolutional block | Checks whether the model focuses on the lesion and not on artefacts or text labels |

**Why sensitivity matters:** in cancer screening a missed malignancy (false negative) is much more costly
than a false alarm, so the evaluation reports sensitivity for the malignant class next to overall accuracy.

## Project structure

```
breast-cancer-detection/
├── app/app.py                 # Gradio demo
├── configs/                   # experiment configs (YAML)
├── docs/images/               # figures for this README
├── results/                   # saved test metrics, training log and config
├── notebooks/                 # Colab training notebook
├── scripts/prepare_busi.py    # raw BUSI → duplicates removed → stratified splits
├── src/bcd/
│   ├── config.py              # YAML config + defaults
│   ├── data.py                # transforms, datasets, loaders, class weights
│   ├── model.py               # backbone factory + Grad-CAM target layers
│   ├── metrics.py             # sensitivity, specificity, AUC, ...
│   ├── train.py               # training loop with early stopping
│   ├── evaluate.py            # test metrics, confusion matrix, ROC plots
│   ├── predict.py             # batch inference + Grad-CAM overlays
│   ├── gradcam.py             # Grad-CAM implementation
│   └── utils.py               # seeding, device, checkpoints
├── tests/                     # pytest smoke tests on synthetic data
└── .github/workflows/ci.yml   # CI on every push
```

## Limitations and future work

- BUSI is small (780 images) and comes from a single hospital, so results may not carry over to other
  scanners or populations. External validation is needed.
- BUSI contains duplicate images: Pawłowska et al. (2023) found that 155 of the 780 images are copies of others. The
  results above come from a split made before `prepare_busi.py` removed duplicates, so copies of the same image may
  be in both the training and test sets, and the scores may be too optimistic. Retraining on the cleaned split is
  the first next step.
- Some BUSI images contain text labels and the radiologist's measurement marks ("+" calipers) placed on the
  lesion. A model can learn these as shortcuts. The Grad-CAM maps here look lesion-focused, but a careful
  study would mask or crop these marks out.
- Possible next steps: 5-fold cross-validation, segmentation-guided classification using the BUSI masks,
  calibration (temperature scaling), and training on several datasets at once.

## References

- W. Al-Dhabyani, M. Gomaa, H. Khaled, A. Fahmy. *Dataset of breast ultrasound images.* Data in Brief 28, 104863 (2020).
- A. Pawłowska, P. Karwat, N. Żołek. *Letter to the Editor. Re: "Dataset of breast ultrasound images".* Data in Brief 48, 109247 (2023). [doi:10.1016/j.dib.2023.109247](https://doi.org/10.1016/j.dib.2023.109247)
- R. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV (2017).
- M. Tan, Q. Le. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML (2019).
- F. A. Spanhol et al. *A Dataset for Breast Cancer Histopathological Image Classification (BreakHis).* IEEE TBME (2016).

## License

MIT, see [LICENSE](LICENSE). The datasets have their own licenses and terms of use.
