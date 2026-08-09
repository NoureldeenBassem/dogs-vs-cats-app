# Dogs vs Cats Classifier

Upload a photo, get "cat" or "dog". Built with Streamlit + TensorFlow.

**Macro F1 = 0.9896** on the held-out test set (2,495 images never seen during training or tuning).

## The model

MobileNetV2 pretrained on ImageNet, fine-tuned on the
[Dogs vs Cats](https://www.kaggle.com/datasets/blourdhuraju/dogs-vs-cats-classification) dataset:

1. Stage 1 - freeze the base, train a new classification head
2. Stage 2 - unfreeze the top layers, fine-tune at `lr=1e-5`

The decision threshold (`0.61`) was tuned on the validation set to maximise macro F1,
so it is not the usual `0.5`.

### Test set results

```
              precision    recall  f1-score   support

        cats     0.9872    0.9920    0.9896      1248
        dogs     0.9919    0.9872    0.9895      1247

    accuracy                         0.9896      2495
   macro avg     0.9896    0.9896    0.9896      2495
```

## Files

| File | What it is |
|---|---|
| `streamlit_app.py` | the web app |
| `requirements.txt` | dependencies |
| `dogs_vs_cats_best_model.keras` | the trained model, 9.6 MB |

## Run locally

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then open http://localhost:8501

## Python version

Use **Python 3.12**. TensorFlow does not publish wheels for Python 3.14 yet, so a 3.14
environment fails to install the dependencies. On Streamlit Community Cloud the version is
chosen under `Advanced settings` when the app is first deployed.

## Deploy

Deployed on [Streamlit Community Cloud](https://share.streamlit.io): sign in with GitHub,
`Create app`, pick this repo, main file `streamlit_app.py`.
