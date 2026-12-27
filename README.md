# Prediction of Body Condition Score in Sumatran Elephants Using Drone Photogrammetry Images and Deep Learning

Web application prototype and trained model weights for the manuscript:

> **Prediction of Body Condition Score in Sumatran Elephants Using Drone Photogrammetry Images and Deep Learning**
> Submitted to *Journal of Natural Resources and Environmental Management* (JPSL)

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

## 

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

