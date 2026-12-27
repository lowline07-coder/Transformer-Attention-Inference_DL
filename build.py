"""Run DL_PR6.ipynb from a clean kernel, export HTML, write README.md and make the git commits.

Usage: python build.py --name "Your Name" --email you@example.com [--video URL]
"""
import argparse, json, os, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--name")
ap.add_argument("--email")
ap.add_argument("--video", default="ADD-YOUR-VIDEO-LINK-HERE")
args = ap.parse_args()
os.chdir(os.path.dirname(os.path.abspath(__file__)))

def run(*cmd):
    subprocess.run(cmd, check=True)

run(sys.executable, "-m", "pip", "install", "-q", "transformers>=4.55,<5", "torch", "datasets", "sentencepiece", "protobuf",
    "matplotlib", "seaborn", "numpy", "pandas", "scikit-learn", "nbconvert", "ipykernel")
print("Running the notebook (this takes a while on CPU)...")
run(sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=-1", "DL_PR6.ipynb")
run(sys.executable, "-m", "nbconvert", "--to", "html", "DL_PR6.ipynb")

r = json.load(open("results.json"))
t = r["timing"]
trunc = "\n".join(f"| {x['max_length']} | {x['accuracy']:.3f} | {x['seconds']} |" for x in r["truncation"])
hall = "\n".join(f"| {x['prompt']} | {' '.join(x['output'].split()).replace('|', '/')} | {x['grade']} |" for x in r["hallucination"])
(tn, fp), (fn, tp) = r["confusion"]

readme = f"""# DL PR 6: Opening the Transformer

Attention, encoder, decoder and inference with pretrained models. No training or fine-tuning.

## Models

| Hugging Face model ID | Experiments |
|---|---|
| `distilbert-base-uncased-finetuned-sst-2-english` | Sentiment, tokenizer, attention, positional embeddings, LayerNorm, evaluation |
| `distilbert-base-uncased` | Fill-mask |
| `gpt2` | Causal attention, greedy loop, decoding strategies, KV-cache, hallucination |
| `t5-small` | Translation, summarisation, cross-attention |

## Concepts

**Self-attention.** Each token makes a Query, Key and Value. Its new vector is a weighted average of all Values, with weights softmax(QKᵀ/sqrt(d_k)). The division stops softmax from saturating. A hand-written version matched DistilBERT (maximum difference {r['verify_diff']:.1e}).

**Multi-head attention.** The 768 dimensions are split into 12 heads of 64. Each head can learn a different relation, and their outputs are concatenated and mixed.

**Positional encoding.** Attention ignores word order, so position information is added to the embeddings. The original Transformer uses sines and cosines, DistilBERT and GPT-2 learn the vectors, and T5 uses relative position biases.

**Layer normalization.** Each token is normalised over its own features, so it does not depend on batch size or padding, unlike BatchNorm.

**Masked attention.** A causal mask adds -infinity to future positions before softmax, so a decoder cannot look ahead.

**Cross-attention.** Queries come from the decoder, Keys and Values from the encoder, so the decoder can look at the source sentence while writing.

**Inference.** The decoder generates one token at a time and feeds it back. Caching Keys and Values took 100 tokens from {r['kv_off']:.2f} s to {r['kv_on']:.2f} s ({r['kv_speedup']:.2f}x faster).

## Plots

![Attention from scratch](plots/attention_scratch.png)
*Scaled dot-product attention built in NumPy.*

![Attention heads](plots/attention_heads.png)
*Six DistilBERT heads with different behaviours.*

![Positional encoding](plots/positional_encoding.png)
*Sinusoidal positional encoding.*

![Causal mask](plots/causal_mask.png)
*Causal attention: nothing above the diagonal.*

![Cross-attention](plots/cross_attention.png)
*T5 cross-attention between English input and French output.*

![Truncation](plots/truncation_accuracy.png)
*Accuracy against maximum input length.*

![Time vs length](plots/time_vs_length.png)
*Forward-pass time against input length.*

## Evaluation (200 IMDB test reviews)

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| {r['accuracy']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |

Confusion matrix: TN {tn}, FP {fp}, FN {fn}, TP {tp}.

| max_length | Accuracy | Seconds |
|---|---|---|
{trunc}

## Measured disadvantages

**1. Cost and fixed context.** A forward pass took {t['32']:.1f} ms at 32 tokens and {t['512']:.1f} ms at 512 tokens (growth exponent {r['slope']:.2f} from 256 to 512). {r['over_512']} of 200 reviews exceed 512 tokens.

**2. Hallucination.**

| Prompt | GPT-2 output | Grade |
|---|---|---|
{hall}

## Run

`pip install -r requirements.txt`, then open `DL_PR6.ipynb` and Restart & Run All.

## Video

{args.video}
"""
open("README.md", "w", encoding="utf-8").write(readme)
print("Wrote DL_PR6.html, README.md, requirements.txt and plots/")

if os.path.isdir(".git"):
    print("A git repository already exists, so no commits were made.")
elif not (args.name and args.email):
    print("No --name/--email given, so no commits were made.")
else:
    open(".gitignore", "w").write("results.json\n.ipynb_checkpoints/\n")
    run("git", "init", "-q", "-b", "main")
    run("git", "config", "user.name", args.name)
    run("git", "config", "user.email", args.email)
    for files, msg in [(["DL_PR6.ipynb", "requirements.txt", "build.py", ".gitignore"], "Add Transformer notebook, build script and requirements"),
                       (["DL_PR6.html", "plots"], "Add HTML export and attention, encoder, decoder and evaluation plots"),
                       (["README.md"], "Add README with concepts, results and measured disadvantages")]:
        run("git", "add", *files)
        run("git", "commit", "-q", "-m", msg)
    run("git", "log", "--oneline")
