# Opening the Transformer

Attention, encoder, decoder and inference with pretrained models. No training or fine-tuning.

## About the project

This project opens up pretrained Transformer models to see how they work inside. Nothing is trained or fine-tuned. The key equations are rebuilt in NumPy, compared with what the real models do, and the models are then used for real tasks.

Three small models cover the three Transformer families: an encoder-only model that reads and understands text, a decoder-only model that continues text, and an encoder-decoder model that turns one text into another.

## What is done in the notebook

**1. Basics and tokenizer.** Runs sentiment analysis on five sentences, gives a short history of the Transformer with its impact and drawbacks, and shows how text becomes sub-word ids, how padding works and how large the model is. This shows what a one-line pipeline hides.

**2. Self-attention.** Builds scaled dot-product attention and Luong attention in NumPy. It tests why scores are divided by sqrt(d_k), shows that attention ignores word order, and recomputes one real DistilBERT attention head to compare the two.

**3. Heads, position and normalisation.** Plots real attention heads and measures how focused they are. It builds sinusoidal positional encoding, looks at DistilBERT's learned positions and compares LayerNorm with BatchNorm. These are the parts that let attention capture several relations, know word order and stay stable.

**4. Encoder and masking.** Reads the encoder layer by layer, counts where the parameters are and predicts masked words. It then compares bidirectional attention with causal attention, which is why one model suits understanding and the other suits writing.

**5. Decoder and inference.** Translates and summarises with T5, plots which input words each output word attends to, writes a greedy generation loop by hand, compares decoding strategies and times the KV-cache.

**6. Evaluation and application.** Scores the sentiment model on 200 IMDB reviews, studies the effect of truncation and input length, checks GPT-2 for wrong facts, and builds `text_toolkit()`, which returns sentiment, a summary and its French translation.

## Why it matters

Attention is the core of modern translation, search and chat systems. Seeing it computed step by step explains both their strengths (parallel processing and use of context) and their limits (cost on long text, a fixed context window and confident wrong answers).

## Models

| Hugging Face model ID | Experiments |
|---|---|
| `distilbert-base-uncased-finetuned-sst-2-english` | Sentiment, tokenizer, attention, positional embeddings, LayerNorm, evaluation |
| `distilbert-base-uncased` | Fill-mask |
| `gpt2` | Causal attention, greedy loop, decoding strategies, KV-cache, hallucination |
| `t5-small` | Translation, summarisation, cross-attention |

## Concepts

**Self-attention.** Each token makes a Query, Key and Value. Its new vector is a weighted average of all Values, with weights softmax(QKᵀ/sqrt(d_k)). The division stops softmax from saturating.

**Multi-head attention.** The 768 dimensions are split into 12 heads of 64. Each head can learn a different relation, and their outputs are concatenated and mixed.

**Positional encoding.** Attention ignores word order, so position information is added to the embeddings. The original Transformer uses sines and cosines, DistilBERT and GPT-2 learn the vectors, and T5 uses relative position biases.

**Layer normalization.** Each token is normalised over its own features, so it does not depend on batch size or padding, unlike BatchNorm.

**Masked attention.** A causal mask adds -infinity to future positions before softmax, so a decoder cannot look ahead.

**Cross-attention.** Queries come from the decoder, Keys and Values from the encoder, so the decoder can look at the source sentence while writing.

**Inference.** The decoder generates one token at a time and feeds it back. Caching the Keys and Values of earlier tokens avoids recomputing them.
