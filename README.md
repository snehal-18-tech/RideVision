# 🏎️ RideVision – Car Detection & Classification App

RideVision is a deep learning–powered web application that detects and classifies cars using a fine-tuned **EfficientNetB3** model trained on the **Stanford Cars dataset**.

This project includes:
- A **Flask web app** for car recognition
- A **TensorFlow training script** for model fine-tuning
- Integration with **Google Colab** for fast GPU training
- Instructions for reproducibility and deployment

---

## 🚀 Features
- Detects and classifies car models from uploaded images  
- Built using **TensorFlow, Keras, and Flask**  
- Fine-tuned **EfficientNetB3** for high accuracy (>90%)  
- Extensive **data augmentation** to prevent overfitting  
- Real-time web interface for easy testing  

---

## 🧩 Project Structure

```

RideVision/
│
├── app.py                       # Flask web application
├── train_high_accuracy_model.py  # Training script for EfficientNetB3
├── requirements.txt              # Project dependencies
├── README.md                     # This documentation
│
├── templates/                    # HTML templates for the Flask app
├── static/                       # Static files (CSS, JS, images)
│
├── class_indices.json            # (optional) class-to-label mapping
├── car_specifications.json       # (optional) car info file
└── models/                       # (optional, can stay empty or .gitkeep)

```

---

## 🧠 Dataset

This project uses the **Stanford Cars Dataset**.

To keep the repository lightweight, the dataset is **not included here**.  
You can download the dataset or the pre-structured folder from Google Drive:

👉 **[Download Dataset (Google Drive)](https://drive.google.com/drive/folders/1l0FZsGZ7eVU94BA0Ck_Qetv4zdA0oNok?usp=sharing)**

Once downloaded, place it in your Google Drive under:
```

/MyDrive/RideVision/cars_dataset_auto/

````

---

## ⚙️ Installation (Local Setup)

Clone the repository:
```bash
git clone https://github.com/yourusername/RideVision.git
cd RideVision
````

Create and activate a virtual environment:

```bash
python -m venv app_env
app_env\Scripts\activate        # On Windows
# or
source app_env/bin/activate     # On macOS / Linux
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

---

## 🧪 Training the Model (Recommended on Google Colab)

To train your own high-accuracy model, open **Google Colab**, then:

1. Mount your Google Drive:

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```

2. Place your dataset under:

   ```
   /content/drive/MyDrive/RideVision/cars_dataset_auto/
   ```

3. Upload `train_high_accuracy_model.py` to Colab and run:

   ```bash
   !python train_high_accuracy_model.py
   ```

4. After training finishes, models are automatically saved to:

   ```
   /content/drive/MyDrive/RideVision/best_car_model.h5
   /content/drive/MyDrive/RideVision/final_high_acc_car_model.h5
   /content/drive/MyDrive/RideVision/class_indices.json
   ```

👉 *(Optional)* You can also create a Colab Notebook version for others and add its link here.

---

## 📁 Using Pretrained Models

You can also download the pre-trained models here:

👉 **[Download Trained Model (Google Drive)](https://drive.google.com/drive/folders/1l0FZsGZ7eVU94BA0Ck_Qetv4zdA0oNok?usp=sharing)**

After downloading, place them in your project folder:

```
RideVision/
├── app.py
├── best_car_model.h5
├── class_indices.json
```

---

## 💻 Run the Flask App

Once your model files are in place, start the app:

```bash
python app.py
```

Then open in your browser:
👉 [http://localhost:5000](http://localhost:5000)

---

## 📊 Example Results

| Example                      | Prediction | Confidence |
| ---------------------------- | ---------- | ---------- |
| ![car1](static/example1.png) | BMW M5     | 96.3%      |
| ![car2](static/example2.png) | Audi A4    | 94.7%      |

*(Add your own screenshots here for demonstration.)*

---

## 🧾 Requirements

Main libraries used:

```
tensorflow==2.16.1
keras==3.3.3
flask==3.0.3
numpy
pandas
matplotlib
scikit-learn
seaborn
opencv-python
pillow
gunicorn
```

---

## 📚 Tech Stack

* **Frontend:** HTML, CSS, Bootstrap
* **Backend:** Flask
* **ML Framework:** TensorFlow / Keras (EfficientNetB3)
* **Training Environment:** Google Colab (GPU)

---

## 🧑‍💻 Contributing

Contributions are welcome!
If you find bugs or want to improve accuracy or UI, open a pull request or issue.

---

## 📜 License

This project is licensed under the **MIT License**.
See the [LICENSE](LICENSE) file for details.

---

## 💡 Credits

* [Stanford Cars Dataset](http://ai.stanford.edu/~jkrause/cars/car_dataset.html)
* [TensorFlow EfficientNet Models](https://www.tensorflow.org/api_docs/python/tf/keras/applications/EfficientNetB3)
* Developed by Snehal Thombare, Priti Rathi, Sayali Ugalmugale, Sakshi Gambhire 



