# Edge NLP · Offline sentiment analysis

**MUET · October 2025 · Third place, departmental Edge AI Project Competition**

I wanted to see what happens when a model trained on movie reviews reads short messages about deliveries or customer service. This project uses the IMDb dataset for training. The product examples are a way to explore that change of context.

## Model

```text
Review → word IDs → embedding → 1D convolution → max pooling → LSTM → binary score
```

The course implementation used a vocabulary of 5,000 entries, sequences of 200 tokens and a learned 128-dimensional embedding. A convolution looks for local word patterns. The LSTM processes the resulting sequence before the final classification.

This version separates training from inference, handles unknown words consistently and saves the vocabulary alongside the model. It does not require a separate GloVe download.

## Run the model

Use Python 3.11 or 3.12 in a virtual environment. The first installation and initial IMDb download require internet access.

```sh
python -m pip install -r requirements.txt
python sentiment.py --smoke
python sentiment.py --train
python sentiment.py --predict "The package arrived early but the screen was cracked."
```

- **Smoke test** runs one training step on synthetic inputs and checks that saving and loading preserve the output. It does not download the dataset.
- **Training** fits three epochs and reports the held-out IMDb result. Saved files go into `artifacts/`.
- **Prediction** reads the two saved files locally. Use artifacts you created yourself. The printed score is the model’s positive-class output.

To try a smaller training run, use `python sentiment.py --train --limit 512 --epochs 1`. This overwrites the local artifacts. Treat a small run as a pipeline check.

## Why the dataset matters

| Example input | What to look for |
| --- | --- |
| The story was excellent. | Language similar to the training data |
| The delivery was excellent. | A familiar adjective in a new context |
| The delivery was fast but the screen was cracked. | Two opinions compressed into one label |

An IMDb evaluation only measures performance on movie reviews. A useful next experiment would use labelled customer messages and record model size, latency and memory on a named device. I have not reported customer-domain accuracy or an embedded-device benchmark here.

Run `python -m unittest -v` to check the text encoding without installing TensorFlow.

[All engineering projects](https://github.com/aamiralimashori/engineering-projects)
