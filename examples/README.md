# examples — what the model actually does

Run on 2026-12-11 with the script in this repo:

```bash
python code --data-dir /path/to/wavs --epochs 10 --out-dir examples
python code --predict /path/to/one.wav
```

| File | What it is |
| --- | --- |
| [`confusion_matrix.png`](confusion_matrix.png) | The confusion matrix from the held-out 20% (288 clips, 8 emotions) |
| [`training-log.txt`](training-log.txt) | The full run: 1,440 clips loaded, per-epoch accuracy, classification report, final score |
| [`prediction.txt`](prediction.txt) | A real prediction on one clip: `happy 99.7%`, with the score for every class |

Numbers from that run: **56.9% accuracy** on the held-out set, macro F1 **0.578**. Training accuracy reached 0.944, so
the model overfits after about 5 epochs; 10 epochs was the setting used here.

## Two things to know

1. **The dataset link in this README was wrong.** It points at `openslr.org/107`, which is the Totonac corpus, not
   TESS. TESS itself is behind a Kaggle/form download, so this run used **RAVDESS** (1,440 clips, 24 actors,
   8 emotions), the same task with a freely downloadable corpus. Point `--data-dir` at a TESS folder and the same
   script works: labels come from the file name, either an emotion word or the RAVDESS code.
2. **`code` did not run as committed.** The file had a stray leading space on every `def`, a top-level `for` loop mixed
   with the functions, a `plt.show()` that writes nothing, and no confusion matrix. It is now a working script with
   `--data-dir`, `--predict`, `--epochs`, and it writes `confusion_matrix.png` plus the trained model.

The trained model (`emotion_model.keras`, 24 MB) is not committed; `.gitignore` keeps it out.
