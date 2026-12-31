<h1 align="center">GI Endoscopy Image Classification</h1>

Compare gastrointestinal image classifiers using calibration metrics, model size and Grad-CAM visualizations.

<p align="center">
  Compare two deep learning models on eight types of gastrointestinal endoscopy images and flag low-confidence predictions for review.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white" alt="Keras">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Kaggle-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle">
</p>

<!-- Add a screenshot of the dashboard here.
<p align="center"><img src="./assets/demo.png" alt="Dashboard showing a predicted image class, confidence score, and review flag" width="800"></p>
-->

> [!WARNING]
> This research prototype has no clinical validation. It is not a medical device and must not be used for diagnosis or clinical decisions.

## Contents

- [About](#about)
- [Results](#results)
- [Dataset](#dataset)
- [How training works](#how-training-works)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Running it locally](#running-it-locally)
- [Limitations](#limitations)
- [Credits and licensing](#credits-and-licensing)
- [Author](#author)

## About

Upload an endoscopy image to the Streamlit dashboard to see its predicted class, confidence score, and charts. You can run **ResNet101V2**, **EfficientNetB3**, or both. Set a confidence threshold to flag uncertain predictions for human review.

The project also explores a problem with evaluating endoscopy classifiers. Frames captured moments apart can look almost identical. A random split can put one frame in training and a near copy in testing, making accuracy look better than it would on unfamiliar images.

To reduce this risk, the training pipeline groups visually similar images before splitting the data. Each group stays entirely within one split, and the test set is reserved for the final evaluation.

## Results

On **603 held-out images**, ResNet101V2 classified just **one more image correctly** than EfficientNetB3. Their accuracy intervals overlap almost completely. EfficientNetB3 achieved similar results with roughly a quarter of the parameters.

| Metric | ResNet101V2 | EfficientNetB3 |
| :--- | ---: | ---: |
| Parameters (approx.) | 44 million | 12 million |
| Accuracy without augmentation | 93.70% | 93.53% |
| Accuracy with flip TTA | **94.03%** | **93.86%** |
| 95% confidence interval with flip TTA | 91.85%–95.66% | 91.66%–95.52% |
| Macro-F1 with flip TTA | 0.9398 | 0.9384 |
| Expected calibration error without augmentation | 0.0308 | 0.0329 |

**Flip test-time augmentation (TTA)** averages predictions for an image and its flipped version. It improved accuracy by 0.33 percentage points for both models, though confidence scores became slightly less well calibrated.

**Macro-F1** gives each class equal weight. **Expected calibration error (ECE)** measures how closely confidence scores match observed accuracy. Lower ECE indicates better calibration.

## Dataset

The public **Kvasir** dataset contains **4,000 images**, with **500 images per class**.

| Group | Class labels |
| :--- | :--- |
| Normal anatomical landmarks | `normal-cecum`, `normal-pylorus`, `normal-z-line` |
| Findings | `esophagitis`, `polyps`, `ulcerative-colitis` |
| Procedure-related images | `dyed-lifted-polyps`, `dyed-resection-margins` |

The split targets **70% training**, **15% validation**, and **15% testing**. Keeping similar frames together produced a final test set of 603 images.

## How training works

1. **Download the data.** The Kaggle notebook downloads the dataset automatically.
2. **Group similar frames.** The pipeline computes a 64-bit perceptual hash for each image. It links images whose hashes differ by four bits or fewer into groups.
3. **Create the splits.** A stratified, group-aware split uses 20 folds and seed 42. The pipeline checks that no group appears in more than one split.
4. **Build the classifiers.** Both models start with ImageNet weights. A new classification head applies pooling, batch normalization, dropout, a 256-unit Swish layer, another dropout layer, and an eight-class softmax.
5. **Train in two stages.** The first stage trains the classification head. The second fine-tunes the backbone with early stopping and learning-rate reduction.
6. **Evaluate and export.** A single final evaluation compares plain predictions with flip TTA. The notebook saves the models, training curves, confusion matrices, split file, and `results.json` in `gi_results.zip`.

| Stage | Trainable layers | Initial learning rate | Maximum epochs |
| :--- | :--- | ---: | ---: |
| 1. Train the head | Classification head only | `1e-3` | 10 |
| 2. Fine-tune | Head and backbone, with batch normalization frozen | `1e-4` | 40 |

Training uses AdamW with `1e-4` weight decay, label smoothing of `0.05`, mixed precision, and a batch size of 32 per GPU. Only training images receive augmentation during fitting.

## Tech stack

| Part | Tool |
| :--- | :--- |
| Language | Python |
| Deep learning | TensorFlow, Keras |
| Pretrained models | ResNet101V2 and EfficientNetB3 with ImageNet weights |
| Image grouping | Perceptual hashing |
| Training environment | Kaggle GPU notebook |
| Dashboard | Streamlit |

## Project structure

| File | What it does |
| :--- | :--- |
| [`gi_pipeline.ipynb`](./gi_pipeline.ipynb) | Runs the full training and evaluation pipeline in one Kaggle notebook cell |
| [`gi_pipeline_cell.py`](./gi_pipeline_cell.py) | Provides the same pipeline as a Python script |
| [`app.py`](./app.py) | Runs the dashboard with model selection, charts, and review flags |
| [`test_dashboard.py`](./test_dashboard.py) | Shows the predicted class and confidence for one image |
| [`test.py`](./test.py) | Opens a file picker and prints the prediction and confidence in the terminal |
| [`requirements.txt`](./requirements.txt) | Lists the packages needed to run the apps |

## Running it locally

You need **Python 3.10 or newer** and the trained model files. The repository omits the large `.keras` files. If you already have `gi_results.zip`, skip the training step.

### 1. Train the models on Kaggle

Open [`gi_pipeline.ipynb`](./gi_pipeline.ipynb) on Kaggle, enable a GPU, and run the single code cell. The notebook trains both models and writes the results to `/kaggle/working/gi_results`.

Download `gi_results.zip` from the notebook outputs.

### 2. Set up the local app

Extract the archive. Place the `*_final.keras` files directly beside `app.py`, or put the extracted `gi_results/` folder beside it.

From the repository root, install the dependencies.

```bash
python -m pip install -r requirements.txt
```

### 3. Launch the dashboard

```bash
python -m streamlit run app.py
```

Choose one or both models in the sidebar, set the review threshold, and upload an image. When both models are selected, the app averages their class probabilities. If the resulting confidence falls below your threshold, the app flags the prediction for human review.

> [!TIP]
> If a model fails to load with a `quantization_config` error, your local Keras version may be older than the training environment. Try upgrading both packages with `python -m pip install --upgrade keras tensorflow`.

### 4. Try the simpler interfaces

For a minimal Streamlit page with a single prediction and confidence score, run the following command.

```bash
python -m streamlit run test_dashboard.py
```

For terminal output, run the file picker on a computer with a desktop environment.

```bash
python test.py
```

## Limitations

- **Repeatability.** Each model was trained once on one split. Variation across runs and splits remains unknown.
- **Generalization.** The models have not been independently tested on images from other hospitals, cameras, or patient populations.
- **Unrelated images.** Every input receives one of the eight labels. A confidence threshold cannot reliably screen out unrelated images.
- **Uncertainty.** Similar frames can still appear together within the test set. The reported confidence intervals may therefore be too narrow.
- **Clinical use.** The project has not undergone clinical validation.

## Credits and licensing

**Dataset** — Pogorelov, K., et al. (2017). *KVASIR: A multi-class image dataset for computer aided gastrointestinal disease detection.* Proceedings of ACM MMSys.

**Models** — Keras implementations of ResNet101V2 and EfficientNetB3 with ImageNet weights.

The code license is pending. The Kvasir dataset has separate terms. Check those terms before reusing or redistributing the images.

## Author

**Chandan MHJ**

[![GitHub](https://img.shields.io/badge/GitHub-chandanmhj-181717?logo=github&logoColor=white)](https://github.com/chandanmhj)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-chandanmhj-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/chandanmhj)
[![Website](https://img.shields.io/badge/Website-chandanmhj.in-000000?logo=googlechrome&logoColor=white)](https://chandanmhj.in)
