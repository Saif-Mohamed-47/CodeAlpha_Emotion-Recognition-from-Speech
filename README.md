# CodeAlpha_Emotion-Recognition-from-Speech
# 🎧 Emotion Recognition from Speech using TESS Dataset

This project uses deep learning (CNN) and MFCC audio features to recognize emotions in speech based on the [TESS dataset](https://www.openslr.org/107).

## 👀 See it working

- [`examples/confusion_matrix.png`](examples/confusion_matrix.png): the confusion matrix from a real training run (1,440 clips, 8 emotions, 56.9% held-out accuracy), with the full log in [`examples/training-log.txt`](examples/training-log.txt).
- [`examples/prediction.txt`](examples/prediction.txt): the model's scores on one clip, `happy 99.7%`.

*The run used RAVDESS, not TESS: the dataset link below points at the wrong corpus and TESS itself needs a form or a Kaggle account. [`examples/README.md`](examples/README.md) explains that, and the fix to `code`, which did not run as committed.*

## 📂 Dataset

Please download the TESS dataset and place it in the project root directory under the folder named `TESS/`.

##📌 Features

✅ Speech-based emotion recognition  
✅ MFCC feature extraction  
✅ CNN-based classification model  
✅ Predict emotion from your own `.wav` audio file  
✅ Tested on [TESS Dataset](https://www.openslr.org/107


##⚙️ How It Works

1. Load `.wav` audio files from the TESS dataset
2. Extract **MFCC features** (Mel-frequency cepstral coefficients)
3. Train a **CNN** model on extracted features
4. Evaluate accuracy and test with custom audio


## 🧠 Model

- Extracts MFCCs from `.wav` files
- Trains a CNN to classify emotions like happy, sad, angry, etc.
- Can test custom `.wav` files

## 🧪 Run Predictions

```bash
python predict_single.py path/to/your_audio.wav
