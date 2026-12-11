# 🎧 Emotion Recognition from Speech (CNN + MFCCs)

A small CNN over 40 MFCC coefficients that classifies the emotion in a speech clip. The same script trains on either corpus: TESS or RAVDESS.

## Results

| Corpus | Split | Held-out accuracy |
| --- | --- | --- |
| TESS, 2,800 clips, 7 emotions, 2 actresses | random 80/20, seed 42 | **99.6%** on 560 clips |
| TESS, same data | one actress held out (train on OAF, test on YAF) | **66.4%** on 1,400 clips |
| RAVDESS, 1,440 clips, 8 emotions, 24 actors | random 80/20, seed 42 | **56.9%** on 288 clips |

10 epochs, batch size 32, `random_state=42`, the settings in `code`.

**Why the TESS random-split number is so high:** TESS has two actresses reading the same 200 target words, so a random split puts the same voice and the same sentences on both sides and the model can recognise the speaker and the word instead of the emotion. Hold one actress out and accuracy falls to 66.4%. RAVDESS spreads 24 actors, so its random split leaks less, but the corpus is harder: 56.9%. The 66.4% is the number to trust for a voice the model has never heard.

## 👀 See it working

- [`examples/confusion_matrix.png`](examples/confusion_matrix.png): the confusion matrix from the RAVDESS run (288 held-out clips, 8 emotions, 56.9% accuracy), with the full log in [`examples/training-log.txt`](examples/training-log.txt).
- [`examples/prediction.txt`](examples/prediction.txt): the model's scores on one clip, `happy 99.7%`.

## 📂 Dataset

Both corpora are free and need no form. Put the `.wav` files in one folder and point `--data-dir` at it; labels come from the file name.

- **TESS** (Toronto emotional speech set): 2,800 clips, 2 actresses, 7 emotions. U of T Dataverse, CC BY-NC 4.0: <https://doi.org/10.5683/SP2/E8H2MF>. File names are `<speaker>_<word>_<emotion>.wav`, for example `OAF_back_angry.wav`. "Calm" is one of the 200 target words, so the emotion is always the last field.
- **RAVDESS**: 1,440 speech clips, 24 actors, 8 emotions. <https://zenodo.org/record/1188976>. The emotion is the third field, for example `03-01-05-01-01-01-01.wav`.

```bash
python code --data-dir TESS --epochs 10     # train, writes confusion_matrix.png + model
python code --predict path/to/one.wav       # predict one file with the saved model
```

## 🧠 How it works

1. Load `.wav` files from the data folder and read the emotion from each file name.
2. Extract 40 MFCC coefficients per clip, cut or pad to 130 frames.
3. Train a small CNN (two conv + pooling blocks, dense 128, dropout 0.3) on an 80/20 split.
4. Evaluate on the held-out 20% and predict the emotion of any new `.wav`.
