# Edge NLP · Offline sentiment analysis

**MUET · October 2025** · Third place in the departmental Edge AI competition

I trained a sentiment model on film reviews. Then I tried a sentence about a delivery. Could the model recognise an unhappy customer if the message started with praise for fast shipping?

## Try a review in your browser

[Download the ZIP](https://github.com/aamiralimashori/edge-nlp-customer-feedback/archive/refs/heads/main.zip), extract it and open **demo.html**. I made a small, separate classifier so you can see exactly which words influence a score. Everything runs locally.

[![The browser example recognises two words in The delivery was excellent. The training data has no examples of delivery.](preview.png)](https://github.com/aamiralimashori/edge-nlp-customer-feedback/archive/refs/heads/main.zip)

Choose **Mixed message**. The tiny film vocabulary has no evidence for this sentence. Add the four delivery examples and the positive and negative words balance out. The tie hides a complaint about a cracked screen.

Now try **Negation**. Deleting “not” leaves the score unchanged. That tells you something about the training examples, even before looking at the code.

The browser example fits multinomial Naive Bayes with equal class priors and add-one smoothing on eight or twelve invented sentences. Its scores belong to that teaching example alone.

## Run the CNN–LSTM

My [Python model](sentiment.py) uses a learned embedding, a one-dimensional convolution, max pooling and an LSTM. It reads up to 200 tokens from a vocabulary of 5,000 entries. The first setup and IMDb download require internet access.

Use Python 3.11 or 3.12 in a fresh virtual environment. The default setup uses TensorFlow.

```sh
python -m pip install -r requirements.txt
python sentiment.py --smoke
python sentiment.py --train
python sentiment.py --predict "The package arrived early but the screen was cracked."
```

- **Smoke test** runs one training step on two synthetic inputs, saves and reloads the model and checks that its predictions survive the round trip. It works without the IMDb dataset.
- **Training** fits three epochs and prints the held-out IMDb result. A shorter run with `--train --limit 512 --epochs 1` checks the pipeline. Either run replaces local files in `artifacts/`.
- **Prediction** uses the saved model and word index offline. Use artifacts you trained yourself.

<details>
<summary>Alternative CPU check with Keras 3 and JAX</summary>

In a separate Python 3.12 environment, install the optional packages and run the same smoke test.

```sh
python -m pip install -r requirements-jax.txt
python sentiment.py --smoke --backend jax
```

</details>

Run `python -m unittest -v` to check tokenisation, unknown words, padding and truncation without installing a machine learning framework.

## What I’d measure next

An IMDb score describes film reviews. For a customer support application, I’d label a separate set of messages, keep mixed complaints as their own test group, and measure latency and memory on the target device. I haven’t measured those results here.

[All engineering projects](https://github.com/aamiralimashori/engineering-projects)
