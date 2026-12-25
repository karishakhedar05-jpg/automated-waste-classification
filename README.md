# Automated Waste Classification Using Deep Learning



## 1. Project Overview



Automated Waste Classification is a deep learning project developed in the Sustainability domain. It uses image classification to identify different types of waste automatically.



The project uses **MobileNetV2 Transfer Learning** to classify waste images into six categories. A trained model is converted into ONNX format and deployed through a Streamlit web application.



Users can upload an image and receive a predicted waste category along with the model's confidence scores.



## 2. Objectives



- Develop a deep learning model for automated waste classification.

- Apply transfer learning using MobileNetV2.

- Classify waste images into six categories.

- Evaluate model performance using a separate test dataset.

- Analyze classification errors and identify areas for improvement.

- Deploy the trained model through a user-friendly Streamlit application.

- Use ONNX Runtime for local model inference.



## 3. Dataset



**Dataset:** Garbage Classification



**Source:** [Kaggle - Garbage Classification Dataset](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification)



The dataset contains 2,527 images belonging to six waste categories.



| Waste Category | Number of Images |

|---|---:|

| Cardboard | 403 |

| Glass | 501 |

| Metal | 410 |

| Paper | 594 |

| Plastic | 482 |

| Trash | 137 |

| **Total** | **2,527** |



### Dataset Split



| Dataset | Images |

|---|---:|

| Training | 1,768 |

| Validation | 328 |

| Testing | 431 |

| **Total** | **2,527** |



The predefined dataset split was used. The training, validation, and test sets were checked for overlap. The held-out test set was reserved for final model evaluation.



The dataset itself is not included in this repository. Please download it from the original Kaggle source and check its licensing conditions before reuse.



## 4. Technologies Used



- Python

- TensorFlow and Keras

- MobileNetV2

- NumPy

- Pandas

- Matplotlib

- Scikit-learn

- ONNX

- ONNX Runtime

- Streamlit

- Pillow



**Development environment:** Google Colab with GPU support for model training, and Windows with Anaconda for local application development and inference.



## 5. Model Architecture



The project uses MobileNetV2 with ImageNet pretrained weights.



The architecture consists of:



1. MobileNetV2 pretrained base model.

2. Global Average Pooling layer.

3. Dropout layer.

4. Dense output layer with six neurons and softmax activation.



**Input image size:** 224 x 224 x 3



**Output classes:** 6



### Training Approach



**Phase 1 - Transfer Learning**



- Used pretrained MobileNetV2 weights.

- Trained the classification layers.

- Trained for 15 epochs.



**Phase 2 - Fine-Tuning**



- Unfroze the final 30 layers of MobileNetV2.

- Kept Batch Normalization layers frozen.

- Used a learning rate of 0.00001.

- Fine-tuned for 8 epochs.



The fine-tuned model was selected based on validation performance.



### Image Preprocessing



- Images were resized to 224 x 224 pixels.

- Images were converted to RGB.

- Pixel values were scaled to the range [-1, 1].

- The same preprocessing approach was used during local inference.



## 6. Model Evaluation



The final model was evaluated on the independent test dataset containing 431 images.



### Overall Test Performance



| Metric | Result |

|---|---:|

| Test Accuracy | 87.01% |

| Test Loss | 0.4101 |

| Correct Predictions | 375 |

| Incorrect Predictions | 56 |

| Total Test Images | 431 |



### Classification Report



| Category | Precision | Recall | F1-score |

|---|---:|---:|---:|

| Cardboard | 0.9545 | 0.9000 | 0.9265 |

| Glass | 0.8588 | 0.8902 | 0.8743 |

| Metal | 0.8939 | 0.8676 | 0.8806 |

| Paper | 0.9000 | 0.9167 | 0.9083 |

| Plastic | 0.7901 | 0.8649 | 0.8258 |

| Trash | 0.7391 | 0.5862 | 0.6538 |

| **Macro Average** | **0.8561** | **0.8376** | **0.8449** |

| **Weighted Average** | **0.8704** | **0.8701** | **0.8691** |



### Evaluation Analysis



- The model achieved its highest F1-score for cardboard.

- Paper also showed strong classification performance.

- Trash had the lowest recall, indicating difficulty identifying this category.

- Some confusion occurred between visually similar categories, particularly plastic and glass.

- The relatively small number of trash images may have contributed to weaker performance.



Evaluation files, including the confusion matrix, classification report, and misclassification analysis, are available in the `results/` folder.



## 7. ONNX Model Conversion



The final trained Keras model was converted into ONNX format for local deployment.



The ONNX model was checked and tested against the original Keras model using sample input tensors.



The maximum absolute difference between their outputs was approximately 0.00000513. The outputs passed the numerical comparison test.



ONNX Runtime is used for local inference, avoiding the need to load TensorFlow in the deployed application.



## 8. Project Structure



```text

automated-waste-classification/

|

|-- app.py

|-- predict.py

|-- requirements.txt

|-- README.md

|-- .gitignore

|

|-- class_names.json

|-- model_metadata.json

|-- final_waste_classifier.onnx

|

|-- models/

|   |-- final_waste_classifier.keras

|   |-- mobilenetv2_baseline.keras

|

|-- results/

|   |-- classification_report.csv

|   |-- confusion_matrix.png

|   |-- error_analysis.csv

|   |-- fine_tuning_history.json

|   |-- misclassified_examples.png

|   |-- test_evaluation_summary.json

|   |-- test_predictions.csv

|   |-- training_history.json

|

|-- Screenshots/

|   |-- 01_homepage.png

|   |-- 02_prediction_result.png

|   |-- 03_category_scores.png

|

|-- sample_images/

|

|-- reports/

```



## 9. Installation and Setup



### Step 1: Clone the Repository



```bash

git clone https://github.com/YOUR-USERNAME/automated-waste-classification.git

cd automated-waste-classification

```



Replace `YOUR-USERNAME` with your GitHub username after creating the repository.



### Step 2: Create a Conda Environment



```bash

conda create -n waste_env python=3.11 -y

conda activate waste_env

```



### Step 3: Install Dependencies



```bash

python -m pip install -r requirements.txt

```



## 10. Running the Application



### Streamlit Web Application



Run:



```bash

python -m streamlit run app.py

```



The application will open in your browser.



Upload a supported waste image to view the predicted category and classification scores.



### Command-Line Prediction



To classify an image using the prediction script:



```bash

python predict.py sample_images/test_waste_converted.jpg

```



The prediction script uses the ONNX model and the class names defined in `class_names.json`.



## 11. Application Screenshots



### Homepage



![Application Homepage](Screenshots/01_homepage.png)



### Prediction Result



![Prediction Result](Screenshots/02_prediction_result.png)



### Category Confidence Scores



![Category Scores](Screenshots/03_category_scores.png)



## 12. Limitations



- The dataset contains a limited number of images, particularly for the trash category.

- The model may confuse visually similar waste categories.

- The application performs single-label image classification and predicts one dominant category per image.

- Images containing multiple types of waste may not be classified reliably.

- Model confidence scores are not guaranteed probabilities of correctness.

- Performance on real-world images may differ from performance on the test dataset.



## 13. Future Improvements



- Increase the number and diversity of training images.

- Improve performance on underrepresented categories.

- Experiment with additional deep learning architectures.

- Explore object detection for images containing multiple waste objects.

- Improve robustness under different lighting and background conditions.

- Deploy the application as an online service.



## 14. References



1. Kaggle. [Garbage Classification Dataset](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification).

2. Sandler, M. et al. (2018). [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381).

3. [TensorFlow Documentation](https://www.tensorflow.org/).

4. [ONNX Documentation](https://onnx.ai/).

5. [ONNX Runtime Documentation](https://onnxruntime.ai/).

6. [Streamlit Documentation](https://docs.streamlit.io/).



## 15. Acknowledgements



This project uses the publicly available Garbage Classification dataset from Kaggle and the pretrained MobileNetV2 architecture.



The project was developed as part of the Deep Learning internship project work in the Sustainability domain.



---



**Project:** DL-01 - Automated Waste Classification  

**Domain:** Sustainability  

**Model:** MobileNetV2 Transfer Learning  

**Final Test Accuracy:** 87.01%

