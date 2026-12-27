# Sumatran Elephant Body Condition Score (BCS) Prediction

Web application prototype and trained model weights for the manuscript:

> **Prediction of Body Condition Score in Sumatran Elephants Using Drone Photogrammetry Images and Deep Learning**
> Submitted to *Journal of Natural Resources and Environmental Management* (JPSL), manuscript ID 286.

The application takes a drone image of an elephant and returns a predicted BCS together with the cropped image, the segmentation mask, and the segmented image.

> **Research prototype only.** The model was developed on 32 managed elephants at the Elephant Training Center, Way Kambas National Park, Indonesia. It is not validated for unseen or wild elephants and does not replace assessment by a veterinarian. See [Limitations](#limitations).

## Pipeline

| Step | Model | Role |
|---|---|---|
| 1 | YOLOv8m | Detects elephants. The largest detected elephant is cropped to a square and resized to 384 × 384 pixels. |
| 2 | U-Net | Segments the elephant body. The mask is thresholded at 0.5 and only the largest connected component is kept. |
| 3 | EfficientNetV2-M | Predicts BCS from the segmented image by regression. |

The interface shows the raw prediction and the nearest BCS value observed in the dataset (3.0, 4.5, 5.0, 5.5, 6.0, or 7.0).

## Repository structure

```
.
├── app.py                  # Flask application and inference pipeline
├── requirements.txt
├── templates/
│   └── index.html          # Web interface (in Indonesian)
└── models/                 # Create this folder and place the weights here
```

## Model weights

The weights are too large for the repository and are provided as assets under [Releases](../../releases). Download all three files and place them in a folder named `models/`.

| File | Model | Training configuration |
|---|---|---|
| `best.pt` | YOLOv8m elephant detector | Fine-tuned from `yolov8m.pt` |
| `unet_model_skenario_2.h5` | U-Net | Scenario 2: learning rate 0.0001, dropout 0.3 |
| `efficientnet_model_clean.keras` | EfficientNetV2-M, segmented inputs | Scenario 1: fine-tuning learning rate 0.001, dropout 0.2 |

## Installation

Python 3.11 or later is recommended. The Keras models were saved with Keras 3, which requires TensorFlow 2.16 or later.

```bash
git clone https://github.com/christiawaneko/Prediction-of-Body-Condition-Score-in-Sumatran-Elephants.git
cd Prediction-of-Body-Condition-Score-in-Sumatran-Elephants
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If a model fails to load, update Keras with `pip install --upgrade keras`.

## Usage

```bash
python app.py
```

Open <http://localhost:5001>, upload a JPG, PNG, or WEBP image (maximum 20 MB), and run the prediction. An internet connection is needed to load the interface styling.

Each successful prediction also saves the original, cropped, mask, and segmented images to a local `outputs/` folder.

### API

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Web interface |
| `/predict` | POST | Form field `image`; returns the prediction as JSON |
| `/status` | GET | Reports whether the three models are loaded |

```bash
curl -F "image=@path/to/image.jpg" http://localhost:5001/predict
```

In the JSON response, `bcs_raw` and `bcs_rounded` are on a ×10 scale. A value of 50 means BCS 5.0.

The development server is intended for local use. Do not expose it to a public network.

## Reported performance

| Evaluation | Result |
|---|---|
| U-Net, test set | IoU 0.9742 (dataset-pooled) |
| EfficientNetV2-M with segmented inputs, image-level split (450 test images) | MAE 0.1095, RMSE 0.1446, R² 0.9504 |
| Subject-disjoint trials (test elephants not used in training, except the single BCS 3.0 and 7.0 individuals) | MAE 0.57–0.68, R² ≤ 0.11 |

In the image-level split, all 32 elephants appear in both training and test data. The test images were cropped with ground-truth masks, whereas this application crops with YOLOv8m, so results from the application may differ from the values above.

## Limitations

- The model does not generalize reliably to elephants that were not in the training data.
- BCS 3.0 and 7.0 were each represented by one elephant.
- Results come from a single data partition and a single random seed.
- Performance on wild elephants, full horizontal side views, and BCS values outside 3.0–7.0 has not been tested.

## Data availability

The full dataset (2,995 drone RGB images, segmentation masks, and BCS labels) is not included in this repository. It is owned by the authors and is available from the corresponding author on reasonable request. Requests from outside the research team also require approval from Way Kambas National Park.


## Citation

The manuscript is under review. Please contact the corresponding author before citing this work. The full citation and DOI will be added after publication.

## License

See the `LICENSE` file. The detector was built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is distributed under AGPL-3.0.

