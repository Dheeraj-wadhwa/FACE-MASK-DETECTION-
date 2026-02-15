# SmartVision Face Mask Detection System

This project implements a real-time Face Mask Detection system using OpenCV and MobileNetV2.

## Project Structure

- `dataset/`: Directory to store the dataset images.
    - `with_mask/`: Place images of people wearing masks here.
    - `without_mask/`: Place images of people without masks here.
- `face_detector/`: Contains the Caffe model files for face detection.
    - `deploy.prototxt`
    - `res10_300x300_ssd_iter_140000.caffemodel`
- `data_preprocessing.py`: Helper script for loading and preprocessing data.
- `train_mask_detector.py`: Script to train the mask classifier model.
- `detect_mask_video.py`: Script to run real-time detection on webcam feed.
- `requirements.txt`: List of Python dependencies.

## Setup Instructions

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Prepare Dataset**:
    - You need a dataset of images with and without masks.
    - Place images of people wearing masks in `dataset/with_mask/`.
    - Place images of people **not** wearing masks in `dataset/without_mask/`.
    - Recommended dataset: [Face Mask Detection Dataset (Kaggle)](https://www.kaggle.com/omkargurav/face-mask-dataset) or [RMFD](https://github.com/X-zhangyang/Real-World-Masked-Face-Dataset).

3.  **Train the Model**:
    - Once the dataset is in place, run the training script:
    ```bash
    python train_mask_detector.py
    ```
    - This will train the model and save it as `mask_detector.model`.
    - It will also generate a training loss/accuracy plot `plot.png`.

4.  **Run Real-Time Detection**:
    - Connect a webcam.
    - Run the detection script:
    ```bash
    python detect_mask_video.py
    ```
    - To exit, press `q`.

## Notes

- The face detector is ensuring valid face detection before mask classification.
- The mask classifier is a MobileNetV2 model fine-tuned on your dataset.
- Real-time performance depends on your hardware, but it is optimized for speed.
