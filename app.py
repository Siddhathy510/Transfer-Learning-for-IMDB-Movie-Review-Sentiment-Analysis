"""
Transfer learning, in an Apple-style web page.
Fine-tune DistilBERT on IMDB, then explore it in a polished, animated page.
(Python + HTML + CSS + JS, all in this one file)

Setup (one time):
    pip install torch transformers
    (for an NVIDIA GPU, install the CUDA build of torch from pytorch.org/get-started)

Run:
    python imdb_demo_apple.py              # trains the first time, then opens the page
    python imdb_demo_apple.py --retrain    # train again (also records the loss curve)

If you already trained with an earlier script, the saved model in ./imdb_distilbert
is reused. Run with --retrain once to also get the animated training curve.
"""
import json
import os
import random
import sys
import tarfile
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# ----------------------------- settings -----------------------------
MODEL_NAME = "distilbert-base-uncased"   # the pre-trained model we start from
SAVE_DIR = "imdb_distilbert"             # fine-tuned model is saved here
TRAIN_SAMPLES = 4000                     # out of 25,000 (raise for higher accuracy)
TEST_SAMPLES = 1000                      # out of 25,000
EPOCHS = 2
BATCH_SIZE = 16                          # lower to 8 if the GPU runs out of memory
LR = 2e-5
MAX_LEN = 256
MAX_EXPLAIN_WORDS = 60                   # words scored for the highlight view
MAX_CHARS = 5000                         # longest review accepted by the web page
PORT = 8000
SEED = 42
DATA_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
DATA_FILE = "aclImdb_v1.tar.gz"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------- data -------------------------------
def load_imdb(n_train, n_test):
    """Download the IMDB archive once and read reviews straight from it."""
    if not os.path.exists(DATA_FILE):
        print("Downloading IMDB dataset (~80 MB, one time only)...")
        try:
            urllib.request.urlretrieve(DATA_URL, DATA_FILE)
        except Exception as e:
            sys.exit(f"Download failed: {e}\nDownload it manually from {DATA_URL} "
                     f"and put it next to this script as {DATA_FILE}")

    print("Reading reviews...")
    train, test = [], []
    with tarfile.open(DATA_FILE, "r:gz") as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith(".txt"):
                continue
            parts = [p for p in m.name.split("/") if p not in ("", ".")]
            # expected: aclImdb / train|test / pos|neg / 123_9.txt
            if len(parts) != 4 or parts[1] not in ("train", "test") or parts[2] not in ("pos", "neg"):
                continue
            text = tar.extractfile(m).read().decode("utf-8").replace("<br />", " ")
            label = 1 if parts[2] == "pos" else 0
            (train if parts[1] == "train" else test).append((text, label))

    rng = random.Random(SEED)
    rng.shuffle(train)
    rng.shuffle(test)
    return train[:n_train], test[:n_test]


def make_loader(pairs, tok, shuffle):
    def collate(batch):
        texts, labels = zip(*batch)
        enc = tok(list(texts), truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(labels)
        return enc
    return DataLoader(pairs, batch_size=BATCH_SIZE, shuffle=shuffle, collate_fn=collate)


def to_device(batch):
    return {k: v.to(DEVICE) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    for batch in loader:
        b = to_device(batch)
        labels = b.pop("labels")
        logits = model(**b).logits
        correct += (logits.argmax(-1) == labels).sum().item()
        total += len(labels)
    return correct / total


# ----------------------------- training -----------------------------
def train():
    torch.manual_seed(SEED)
    print(f"Device: {DEVICE}")
    if DEVICE == "cpu":
        print("No GPU found, so training will be slow. "
              "Lower TRAIN_SAMPLES at the top of the file if needed.")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    # Pre-trained body + a NEW, randomly initialised 2-class head on top.
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2,
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1},
    ).to(DEVICE)

    train_pairs, test_pairs = load_imdb(TRAIN_SAMPLES, TEST_SAMPLES)
    train_loader = make_loader(train_pairs, tok, shuffle=True)
    test_loader = make_loader(test_pairs, tok, shuffle=False)

    before = evaluate(model, test_loader)
    print(f"Accuracy before fine-tuning: {before:.1%}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps = EPOCHS * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    acc_curve = [before]
    loss_curve, running = [], []
    start = time.time()
    step = 0
    for epoch in range(EPOCHS):
        model.train()
        for batch in train_loader:
            loss = model(**to_device(batch)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            running.append(loss.item())
            if step % 10 == 0 or step == total_steps:
                loss_curve.append([step, sum(running) / len(running)])
                running = []
            if step % 25 == 0 or step == total_steps:
                print(f"epoch {epoch + 1}/{EPOCHS}  step {step}/{total_steps}  "
                      f"loss {loss.item():.4f}  ({time.time() - start:.0f}s)")
        acc = evaluate(model, test_loader)
        acc_curve.append(acc)
        print(f"Accuracy after epoch {epoch + 1}: {acc:.1%}")

    os.makedirs(SAVE_DIR, exist_ok=True)
    model.save_pretrained(SAVE_DIR)
    tok.save_pretrained(SAVE_DIR)
    with open(os.path.join(SAVE_DIR, "metrics.json"), "w") as f:
        json.dump({
            "before": before, "after": acc_curve[-1],
            "acc_curve": acc_curve, "loss_curve": loss_curve, "total_steps": total_steps,
            "train_samples": len(train_pairs), "test_samples": len(test_pairs),
            "epochs": EPOCHS, "seconds": round(time.time() - start),
        }, f)
    print(f"Saved to ./{SAVE_DIR}")


# ----------------------------- inference ----------------------------
TOK = None
MODEL = None     # fine-tuned model
BASE = None      # same pre-trained model with an untrained head (the "before" picture)
METRICS = {}
LOCK = threading.Lock()


@torch.no_grad()
def pos_probs(model, texts, batch=32):
    """Probability of POSITIVE for each text."""
    out = []
    for i in range(0, len(texts), batch):
        enc = TOK(texts[i:i + batch], truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt").to(DEVICE)
        out += torch.softmax(model(**enc).logits, dim=-1)[:, 1].tolist()
    return out


def summarize(p):
    return {"label": "POSITIVE" if p >= 0.5 else "NEGATIVE",
            "confidence": max(p, 1 - p), "positive": p}


def analyze(text, explain=True, compare=True):
    """Prediction + (optional) word importance by occlusion + (optional) untrained-head comparison."""
    words = text.split()
    n = min(len(words), MAX_EXPLAIN_WORDS) if explain else 0
    # Occlusion: remove one word at a time and see how P(positive) changes.
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(n)]
    with LOCK:
        probs = pos_probs(MODEL, [text] + variants)
        p = probs[0]
        result = {"fine": summarize(p)}
        if explain:
            scores = [p - q for q in probs[1:]] + [0.0] * (len(words) - n)
            result["words"] = [{"w": w, "s": s} for w, s in zip(words, scores)]
            result["explained"] = n
        if compare and BASE is not None:
            result["base"] = summarize(pos_probs(BASE, [text])[0])
    return result


# ------------------------------ web page ----------------------------
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Transfer Learning</title>
<script>
document.documentElement.dataset.theme =
  window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
</script>
<style>
:root{--bg:#f5f5f7;--surface:#fff;--text:#1d1d1f;--muted:#6e6e73;--line:rgba(0,0,0,.08);--blue:#0071e3;
      --pos:#34c759;--neg:#ff3b30;--warn:#ff9f0a;--track:rgba(120,120,128,.16);--nav:rgba(245,245,247,.72);
      --shadow:0 2px 6px rgba(0,0,0,.04),0 14px 44px rgba(0,0,0,.07);--glow:.17;--ease:cubic-bezier(.22,1,.36,1)}
:root[data-theme="dark"]{--bg:#000;--surface:#1c1c1e;--text:#f5f5f7;--muted:#98989d;--line:rgba(255,255,255,.1);
      --blue:#0a84ff;--pos:#30d158;--neg:#ff453a;--track:rgba(120,120,128,.32);--nav:rgba(0,0,0,.6);
      --shadow:0 2px 6px rgba(0,0,0,.4),0 14px 44px rgba(0,0,0,.5);--glow:.3}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html{scroll-behavior:smooth;scroll-padding-top:64px}
body{margin:0;background:var(--bg);color:var(--text);overflow-x:hidden;-webkit-font-smoothing:antialiased;
     font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","SF Pro Text","Segoe UI Variable","Segoe UI",Inter,system-ui,sans-serif;
     transition:background .6s,color .6s}
.glow{position:fixed;top:-240px;left:50%;width:900px;height:520px;margin-left:-450px;border-radius:50%;
      background:var(--blue);filter:blur(150px);opacity:var(--glow);pointer-events:none;z-index:0;
      transition:background 1.2s ease;animation:drift 12s ease-in-out infinite alternate}
@keyframes drift{from{transform:translateX(-90px) scale(1)}to{transform:translateX(90px) scale(1.15)}}
@keyframes up{from{opacity:0;transform:translateY(26px);filter:blur(8px)}}
@keyframes pop{from{opacity:0;transform:translateY(8px) scale(.96)}}
@keyframes shine{to{background-position:300% 0}}

/* navigation */
nav{position:sticky;top:0;z-index:50;height:52px;display:flex;justify-content:center;
    background:var(--nav);backdrop-filter:saturate(180%) blur(20px);-webkit-backdrop-filter:saturate(180%) blur(20px);
    border-bottom:1px solid var(--line);transition:background .6s}
.navin{width:100%;max-width:980px;padding:0 22px;display:flex;align-items:center;gap:26px}
.brand{font-weight:600;font-size:15px;letter-spacing:-.01em;margin-right:auto}
nav a{color:var(--muted);text-decoration:none;font-size:13px;transition:color .25s}
nav a:hover,nav a.on{color:var(--text)}
.theme{background:none;border:0;color:var(--muted);cursor:pointer;padding:4px;display:flex}
.theme:hover{color:var(--text)}
.theme svg{width:18px;height:18px;transition:transform .7s var(--ease)}

.wrap{position:relative;z-index:1;max-width:980px;margin:0 auto;padding:0 22px}
section{padding:72px 0}

/* hero */
.hero{text-align:center;padding:110px 0 60px}
.eyebrow{color:var(--blue);font-size:17px;font-weight:600;letter-spacing:-.01em;margin-bottom:10px}
h1{font-size:clamp(42px,8.6vw,86px);line-height:1.04;font-weight:700;letter-spacing:-.045em;margin:0}
h1 .grad{background:linear-gradient(90deg,#0a84ff,#bf5af2,#ff375f,#0a84ff);background-size:300% 100%;
         -webkit-background-clip:text;background-clip:text;color:transparent;-webkit-text-fill-color:transparent;
         animation:shine 7s linear infinite}
.lead{font-size:clamp(17px,2.4vw,24px);line-height:1.4;color:var(--muted);max-width:660px;margin:22px auto 0;letter-spacing:-.01em}
.cta{margin-top:30px;display:flex;gap:18px;justify-content:center;align-items:center;flex-wrap:wrap}
.a1{animation:up 1s var(--ease) .05s backwards}.a2{animation:up 1s var(--ease) .2s backwards}
.a3{animation:up 1s var(--ease) .35s backwards}.a4{animation:up 1s var(--ease) .5s backwards}
.btn{background:var(--blue);color:#fff;border:0;border-radius:999px;padding:12px 26px;font:inherit;font-size:16px;font-weight:500;
     cursor:pointer;text-decoration:none;display:inline-block;transition:transform .25s var(--ease),filter .2s,opacity .2s}
.btn:hover{filter:brightness(1.1);transform:scale(1.04)}
.btn:active{transform:scale(.96)}
.btn:disabled{opacity:.5;cursor:wait;transform:none}
.link2{color:var(--blue);text-decoration:none;font-size:16px}
.link2:hover{text-decoration:underline}

h2{font-size:clamp(32px,5.6vw,56px);font-weight:700;letter-spacing:-.04em;line-height:1.07;margin:0 0 12px}
.sec-sub{color:var(--muted);font-size:clamp(17px,2vw,21px);line-height:1.4;max-width:620px;margin:0 0 38px;letter-spacing:-.01em}
.muted{color:var(--muted)}
code{background:var(--track);padding:2px 7px;border-radius:7px;font-size:13px}

/* scroll reveal */
.reveal{opacity:0;transform:translateY(30px) scale(.98);filter:blur(6px);
        transition:opacity .9s var(--ease),transform .9s var(--ease),filter .9s var(--ease);transition-delay:var(--d,0s)}
.reveal.in{opacity:1;transform:none;filter:none}

/* cards */
.card{position:relative;background:var(--surface);border-radius:26px;padding:26px;box-shadow:var(--shadow);
      transition:background .6s,transform .5s var(--ease),box-shadow .35s}
.spot::before{content:"";position:absolute;inset:0;border-radius:inherit;pointer-events:none;opacity:0;transition:opacity .35s;
              background:radial-gradient(380px circle at var(--mx,50%) var(--my,0%),rgba(0,113,227,.09),transparent 45%)}
.spot:hover::before{opacity:1}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px}
.step:hover{transform:translateY(-5px)}
.badge{width:40px;height:40px;border-radius:50%;display:grid;place-items:center;font-weight:700;color:#fff;margin-bottom:20px;
       background:linear-gradient(135deg,#0a84ff,#5e5ce6)}
.step h3{font-size:23px;letter-spacing:-.025em;margin:0 0 8px}
.step p{margin:0;color:var(--muted);font-size:16px;line-height:1.45}
.tag{display:inline-block;margin-top:18px;font-size:12px;font-weight:600;color:var(--blue);
     background:rgba(0,113,227,.1);padding:5px 11px;border-radius:99px}

/* stats */
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px}
.stat{text-align:center;padding:38px 18px}
.stat b{display:block;font-size:clamp(46px,7vw,74px);font-weight:700;letter-spacing:-.045em;line-height:1;
        font-variant-numeric:tabular-nums}
.stat span{display:block;margin-top:12px;color:var(--muted);font-size:15px}

/* demo */
.card.focus{box-shadow:0 0 0 4px rgba(0,113,227,.28),var(--shadow)}
textarea{width:100%;min-height:140px;resize:vertical;background:transparent;color:var(--text);border:0;outline:none;
         font:inherit;font-size:21px;line-height:1.5;letter-spacing:-.01em}
textarea::placeholder{color:var(--muted);opacity:.7}
.row{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-top:14px;flex-wrap:wrap}
.chips{display:flex;gap:8px;flex-wrap:wrap}
.chip{background:var(--track);color:var(--text);border:0;border-radius:99px;padding:8px 15px;font:inherit;font-size:14px;
      cursor:pointer;transition:transform .25s var(--ease),background .2s,color .2s}
.chip:hover{transform:translateY(-2px);background:rgba(0,113,227,.15);color:var(--blue)}
.chip:active{transform:scale(.95)}
.toggles{display:flex;gap:22px;flex-wrap:wrap;margin-top:18px;padding-top:16px;border-top:1px solid var(--line)}
.tg{display:flex;align-items:center;font-size:14px;color:var(--muted);cursor:pointer;user-select:none}
.tg input{display:none}
.tg span{width:46px;height:28px;border-radius:99px;background:var(--track);position:relative;margin-right:10px;
         flex:0 0 auto;transition:background .3s}
.tg span::after{content:"";position:absolute;top:2px;left:2px;width:24px;height:24px;border-radius:50%;background:#fff;
                box-shadow:0 2px 5px rgba(0,0,0,.28);transition:transform .4s var(--ease)}
.tg input:checked + span{background:var(--pos)}
.tg input:checked + span::after{transform:translateX(18px)}

/* result */
#result{display:none}
#result.show{display:block}
#result .card{margin-top:16px;animation:up .9s var(--ease) backwards}
#result .card + .card{animation-delay:.12s}
.rtop{display:flex;align-items:center;gap:36px;flex-wrap:wrap}
.ring{width:190px;height:190px;position:relative;flex:0 0 auto}
.ring svg{width:100%;height:100%;transform:rotate(-90deg)}
.ring circle{fill:none;stroke-width:14}
.ring .tr{stroke:var(--track)}
.ring .pg{stroke:var(--pos);stroke-linecap:round;stroke-dasharray:452.39;stroke-dashoffset:452.39;
          transition:stroke-dashoffset 1.3s var(--ease),stroke .6s}
.ring .pg.neg{stroke:var(--neg)}
.mid{position:absolute;inset:0;display:grid;place-content:center;text-align:center}
.mid b{font-size:46px;letter-spacing:-.045em;font-weight:700;line-height:1}
.mid small{color:var(--muted);font-size:13px;margin-top:5px}
#label{font-size:clamp(36px,6vw,54px);font-weight:700;letter-spacing:-.045em;line-height:1.05;transition:color .5s}
.cap{color:var(--muted);font-size:16px;margin-top:6px}
.cmp{margin-top:26px;padding-top:20px;border-top:1px solid var(--line)}
.crow{display:flex;align-items:center;gap:14px;margin-top:14px;font-size:14px}
.crow span{flex:0 0 210px;color:var(--muted)}
.crow em{font-style:normal;opacity:.75}
.crow b{flex:0 0 58px;text-align:right;font-variant-numeric:tabular-nums;font-weight:600}
.bar{flex:1;height:8px;border-radius:99px;background:var(--track);position:relative;overflow:hidden}
.bar::after{content:"";position:absolute;left:50%;top:0;width:2px;height:100%;background:var(--surface);opacity:.9}
.bar i{display:block;height:100%;width:0;border-radius:99px;background:var(--blue);transition:width 1.3s var(--ease)}
#bBase{background:#8e8e93}

/* words */
.head{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:12px}
.head b{font-size:19px;letter-spacing:-.02em}
.legend{display:flex;gap:14px;font-size:12px;color:var(--muted);align-items:center}
.lg i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:-1px}
.words{line-height:2.1;font-size:19px;letter-spacing:-.01em}
.w{position:relative;display:inline-block;padding:3px 6px;border-radius:9px;line-height:1.3;cursor:pointer;
   animation:pop .4s var(--ease) backwards;animation-delay:calc(var(--i,0) * 20ms);
   transition:transform .2s var(--ease),box-shadow .2s}
.w:hover{transform:translateY(-2px);box-shadow:0 0 0 1px var(--line),0 6px 16px rgba(0,0,0,.12)}
.w:hover::after{content:attr(data-tip);position:absolute;bottom:125%;left:50%;transform:translateX(-50%);
                background:var(--text);color:var(--bg);padding:4px 9px;border-radius:8px;font-size:12px;
                white-space:nowrap;z-index:5;pointer-events:none}

/* training */
.grid{stroke:var(--line)}
.ax{fill:var(--muted);font-size:11px}
.curve{fill:none;stroke:var(--blue);stroke-width:3;stroke-linecap:round;stroke-linejoin:round}
.area{fill:url(#ag);opacity:0;transition:opacity 1s ease 1.2s}
.area.on{opacity:1}
.arow{display:flex;align-items:center;gap:14px;margin-top:16px;font-size:14px}
.arow span{flex:0 0 160px;color:var(--muted)}
.arow b{flex:0 0 58px;text-align:right;font-variant-numeric:tabular-nums;font-weight:600}
.arow .bar{height:12px}
.arow .bar::after{display:none}
button.ghost{background:var(--track);color:var(--text);border:0;border-radius:99px;padding:7px 16px;font:inherit;font-size:13px;cursor:pointer;
             transition:transform .2s var(--ease)}
button.ghost:hover{transform:scale(1.05)}
footer{text-align:center;color:var(--muted);font-size:13px;padding:30px 0 70px}

#toast{position:fixed;left:50%;bottom:30px;transform:translate(-50%,30px);background:var(--nav);color:var(--text);
       backdrop-filter:blur(20px);-webkit-backdrop-filter:blur(20px);border:1px solid var(--line);
       padding:11px 20px;border-radius:99px;font-size:14px;opacity:0;pointer-events:none;
       transition:opacity .4s,transform .5s var(--ease);z-index:99}
#toast.show{opacity:1;transform:translate(-50%,0)}

@media(max-width:560px){
  .brand{display:none}
  .navin{justify-content:space-between;gap:12px}
  .hero{padding-top:70px}
  .crow span{flex-basis:120px}.arow span{flex-basis:100px}
  .card{padding:20px;border-radius:22px}
}
@media(prefers-reduced-motion:reduce){
  *,*::before,*::after{animation:none!important;transition-duration:.01ms!important}
  .reveal{opacity:1;transform:none;filter:none}
}
</style>
</head>
<body>
<div class="glow" id="glow"></div>

<nav>
  <div class="navin">
    <span class="brand">Transfer Learning</span>
    <a href="#how" data-s="how">How it works</a>
    <a href="#try" data-s="try">Try it</a>
    <a href="#training" data-s="training">Training</a>
    <button class="theme" id="theme" aria-label="Toggle light and dark">
      <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="2"/><path d="M12 3a9 9 0 0 1 0 18z" fill="currentColor"/></svg>
    </button>
  </div>
</nav>

<div class="wrap">
  <header class="hero">
    <div class="eyebrow a1">DistilBERT &middot; IMDB</div>
    <h1 class="a2">Teach a model<br>to <span class="grad">feel.</span></h1>
    <p class="lead a3">DistilBERT already understood language. We showed it a few thousand movie reviews, and it learned sentiment. That is transfer learning.</p>
    <div class="cta a4"><a class="btn" href="#try">Try it</a><a class="link2" href="#how">How it works &rsaquo;</a></div>
  </header>

  <section id="how">
    <div class="reveal">
      <h2>Learn once.<br>Reuse everywhere.</h2>
      <p class="sec-sub">Instead of training from scratch, we start from a model that already knows language and teach it one new skill.</p>
    </div>
    <div class="steps">
      <div class="card step spot reveal" style="--d:.05s">
        <div class="badge">1</div><h3>Pre-train</h3>
        <p>The model reads enormous amounts of unlabeled text and learns grammar, facts and context. It has no idea about sentiment yet.</p>
        <span class="tag">Unlabeled text</span>
      </div>
      <div class="card step spot reveal" style="--d:.17s">
        <div class="badge">2</div><h3>Fine-tune</h3>
        <p>A tiny classifier is added on top and the model trains on labeled reviews. The language knowledge is reused, not relearned.</p>
        <span class="tag">Labeled IMDB reviews</span>
      </div>
      <div class="card step spot reveal" style="--d:.29s">
        <div class="badge">3</div><h3>Predict</h3>
        <p>Your text flows through the model, which returns a probability for negative and for positive.</p>
        <span class="tag">Your text</span>
      </div>
    </div>
  </section>

  <section id="results">
    <div class="stats reveal" id="statsBox">
      <div class="card stat spot"><b id="sBefore">--</b><span>Accuracy before fine-tuning</span></div>
      <div class="card stat spot"><b id="sAfter" style="color:var(--pos)">--</b><span>Accuracy after fine-tuning</span></div>
      <div class="card stat spot"><b id="sTrain">--</b><span>Reviews it learned from</span></div>
    </div>
  </section>

  <section id="try">
    <div class="reveal">
      <div class="eyebrow">Live demo</div>
      <h2>Write a review.<br>Watch it think.</h2>
      <p class="sec-sub">Type, or tap an example. The ring shows how sure the model is, and the words show what convinced it.</p>
    </div>

    <div class="card reveal" id="inputCard">
      <textarea id="text" placeholder="Type or paste a movie review..."></textarea>
      <div class="row">
        <div class="chips" id="chips"></div>
        <button class="btn" id="go">Analyze</button>
      </div>
      <div class="toggles">
        <label class="tg"><input type="checkbox" id="tLive" checked><span></span>Live while typing</label>
        <label class="tg"><input type="checkbox" id="tExplain" checked><span></span>Highlight key words</label>
        <label class="tg"><input type="checkbox" id="tCompare" checked><span></span>Compare with untrained head</label>
      </div>
    </div>

    <div id="result">
      <div class="card">
        <div class="rtop">
          <div class="ring">
            <svg viewBox="0 0 180 180"><circle class="tr" cx="90" cy="90" r="72"/><circle class="pg" id="pg" cx="90" cy="90" r="72"/></svg>
            <div class="mid"><b id="ringNum">--</b><small>confidence</small></div>
          </div>
          <div>
            <div id="label">--</div>
            <div class="cap">Fine-tuned DistilBERT</div>
          </div>
        </div>
        <div class="cmp" id="cmp">
          <div class="muted" style="font-size:13px">Probability of positive. The white line marks 50%.</div>
          <div class="crow"><span>Pre-trained only <em>(untrained head)</em></span>
            <div class="bar"><i id="bBase"></i></div><b id="bBaseV">--</b></div>
          <div class="crow"><span>Fine-tuned</span>
            <div class="bar"><i id="bFine"></i></div><b id="bFineV">--</b></div>
        </div>
      </div>

      <div class="card" id="wordsCard">
        <div class="head">
          <b>What drove the prediction</b>
          <div class="legend">
            <span class="lg"><i style="background:var(--neg)"></i>pushes negative</span>
            <span class="lg"><i style="background:var(--pos)"></i>pushes positive</span>
          </div>
        </div>
        <div class="words" id="words"></div>
        <div class="muted" style="font-size:13px;margin-top:10px" id="wnote">Click a word to delete it and watch the prediction change.</div>
      </div>
    </div>
  </section>

  <section id="training">
    <div class="reveal">
      <div class="eyebrow">Under the hood</div>
      <h2>Watch it learn.</h2>
      <p class="sec-sub">Loss falls as the model adapts, and accuracy climbs from a coin flip to something useful.</p>
    </div>
    <div id="trainBox" class="reveal">
      <div class="card">
        <div class="head"><b>Training loss</b><button class="ghost" id="replay">Replay</button></div>
        <div id="lossBox"></div>
      </div>
      <div class="card" style="margin-top:16px">
        <div class="head"><b>Test accuracy</b></div>
        <div id="accBox"></div>
      </div>
    </div>
  </section>

  <footer>distilbert-base-uncased, fine-tuned on IMDB. Everything runs locally on your machine.</footer>
</div>
<div id="toast"></div>

<script>
const $ = id => document.getElementById(id);
const pct = x => (x * 100).toFixed(1) + "%";
const RING = 452.39;
let METRICS = null, lastWords = [], reqId = 0, ctrl = null, timer = null, shownConf = 50;
let statsSeen = false, statsRan = false, trainSeen = false, spin = 0;

/* smooth number animation; a newer tween on the same element cancels the older one */
function tween(el, from, to, ms, fn) {
  const token = (el._tw = (el._tw || 0) + 1);
  const t0 = performance.now();
  (function step(t) {
    if (el._tw !== token) return;
    const k = Math.min(1, (t - t0) / ms);
    fn(from + (to - from) * (1 - Math.pow(1 - k, 4)));
    if (k < 1) requestAnimationFrame(step);
  })(t0);
}

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(t._h);
  t._h = setTimeout(() => t.classList.remove("show"), 3500);
}

/* ---------- theme ---------- */
$("theme").onclick = () => {
  const r = document.documentElement;
  r.dataset.theme = r.dataset.theme === "dark" ? "light" : "dark";
  spin += 180;
  $("theme").firstElementChild.style.transform = "rotate(" + spin + "deg)";
};

/* ---------- scroll reveal, nav highlight, card spotlight ---------- */
const io = new IntersectionObserver(es => es.forEach(e => {
  if (!e.isIntersecting) return;
  const el = e.target;
  io.unobserve(el);
  el.classList.add("in");
  setTimeout(() => el.classList.remove("reveal", "in"), 1600);
  if (el.id === "statsBox") { statsSeen = true; maybeStats(); }
  if (el.id === "trainBox") { trainSeen = true; drawTraining(); }
}), { threshold: 0.18 });
document.querySelectorAll(".reveal").forEach(el => io.observe(el));

const so = new IntersectionObserver(es => es.forEach(e => {
  if (e.isIntersecting)
    document.querySelectorAll("nav a").forEach(a => a.classList.toggle("on", a.dataset.s === e.target.id));
}), { rootMargin: "-45% 0px -50% 0px" });
["how", "try", "training"].forEach(id => so.observe($(id)));

document.querySelectorAll(".spot").forEach(el => el.addEventListener("pointermove", e => {
  const r = el.getBoundingClientRect();
  el.style.setProperty("--mx", (e.clientX - r.left) + "px");
  el.style.setProperty("--my", (e.clientY - r.top) + "px");
}));

/* ---------- stats ---------- */
function maybeStats() {
  if (!statsSeen || !METRICS || statsRan) return;
  statsRan = true;
  const m = METRICS;
  tween($("sBefore"), 0, m.before * 100, 1500, v => $("sBefore").textContent = v.toFixed(1) + "%");
  tween($("sAfter"), 0, m.after * 100, 2000, v => $("sAfter").textContent = v.toFixed(1) + "%");
  tween($("sTrain"), 0, m.train_samples, 1700, v => $("sTrain").textContent = Math.round(v).toLocaleString());
}
fetch("/metrics").then(r => r.json()).then(m => {
  if (m.before == null) return;
  METRICS = m;
  maybeStats();
  if (trainSeen) drawTraining();
}).catch(() => {});

/* ---------- examples ---------- */
const EXAMPLES = [
  { name: "Positive",  text: "An absolute masterpiece. The acting, the score and the pacing all work beautifully." },
  { name: "Negative",  text: "Two hours of my life I will never get back. Flat characters and a lazy script." },
  { name: "Mixed",     text: "The first half drags, but the ending is so good that I forgave almost everything." },
  { name: "Tricky",    text: "Not bad at all, I actually enjoyed it far more than I expected to." },
  { name: "Sarcastic", text: "Oh great, another masterpiece that managed to bore me to sleep in ten minutes." }
];
EXAMPLES.forEach(ex => {
  const b = document.createElement("button");
  b.className = "chip";
  b.textContent = ex.name;
  b.onclick = () => { $("text").value = ex.text; analyze(); };
  $("chips").appendChild(b);
});

/* ---------- analyze ---------- */
async function analyze() {
  clearTimeout(timer);
  const text = $("text").value.trim();
  if (!text) { $("result").classList.remove("show"); return; }
  if (ctrl) ctrl.abort();
  ctrl = new AbortController();
  const my = ++reqId;
  $("go").disabled = true;
  $("go").textContent = "Analyzing...";
  try {
    const r = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, explain: $("tExplain").checked, compare: $("tCompare").checked }),
      signal: ctrl.signal
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "Request failed");
    if (my !== reqId) return;
    render(d);
  } catch (e) {
    if (e.name !== "AbortError") toast(e.message);
  } finally {
    if (my === reqId) {
      $("go").disabled = false;
      $("go").textContent = "Analyze";
    }
  }
}

function setBar(k, p) {
  const v = $("b" + k + "V");
  $("b" + k).style.width = (p * 100) + "%";
  tween(v, parseFloat(v.dataset.v || 50), p * 100, 1000, x => v.textContent = x.toFixed(1) + "%");
  v.dataset.v = p * 100;
}

function render(d) {
  const f = d.fine, pos = f.label === "POSITIVE";
  $("result").classList.add("show");
  $("result").offsetWidth;                       /* force layout so transitions run */
  $("pg").classList.toggle("neg", !pos);
  $("pg").style.strokeDashoffset = (RING * (1 - f.confidence)).toFixed(2);
  $("label").textContent = pos ? "Positive" : "Negative";
  $("label").style.color = pos ? "var(--pos)" : "var(--neg)";
  tween($("ringNum"), shownConf, f.confidence * 100, 1100, v => $("ringNum").textContent = Math.round(v) + "%");
  shownConf = f.confidence * 100;
  $("glow").style.background = pos ? "var(--pos)" : "var(--neg)";

  $("cmp").style.display = d.base ? "block" : "none";
  $("cmp").offsetWidth;
  if (d.base) { setBar("Base", d.base.positive); setBar("Fine", f.positive); }

  $("wordsCard").style.display = d.words ? "block" : "none";
  if (d.words) renderWords(d.words, d.explained);
}

function renderWords(ws, explained) {
  lastWords = ws;
  const box = $("words");
  box.innerHTML = "";
  const maxAbs = Math.max(0.0001, ...ws.map(x => Math.abs(x.s)));
  ws.forEach((x, i) => {
    const s = document.createElement("span");
    s.className = "w";
    s.textContent = x.w;
    if (Math.abs(x.s) > 0.004) {
      const a = 0.14 + (Math.abs(x.s) / maxAbs) * 0.5;
      s.style.background = (x.s > 0 ? "rgba(52,199,89," : "rgba(255,59,48,") + a.toFixed(2) + ")";
    }
    s.dataset.tip = (x.s >= 0 ? "+" : "") + (x.s * 100).toFixed(1) + " pts toward positive";
    s.style.setProperty("--i", Math.min(i, 30));
    s.onclick = () => removeWord(i);
    box.appendChild(s);
    box.appendChild(document.createTextNode(" "));
  });
  $("wnote").textContent = (ws.length > explained ? "Only the first " + explained + " words are scored. " : "") +
      "Click a word to delete it and watch the prediction change.";
}

function removeWord(i) {
  $("text").value = lastWords.filter((_, j) => j !== i).map(x => x.w).join(" ");
  analyze();
}

/* ---------- inputs ---------- */
$("go").onclick = analyze;
$("text").addEventListener("keydown", e => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) analyze();
});
$("text").addEventListener("input", () => {
  clearTimeout(timer);
  if (!$("text").value.trim()) {
    $("result").classList.remove("show");
    $("glow").style.background = "var(--blue)";
    return;
  }
  if ($("tLive").checked) timer = setTimeout(analyze, 800);
});
$("text").addEventListener("focus", () => $("inputCard").classList.add("focus"));
$("text").addEventListener("blur", () => $("inputCard").classList.remove("focus"));
["tExplain", "tCompare"].forEach(id => $(id).onchange = () => { if ($("text").value.trim()) analyze(); });

/* ---------- training section ---------- */
function drawTraining() {
  const m = METRICS;
  const lossBox = $("lossBox"), accBox = $("accBox");
  if (!m) { lossBox.innerHTML = '<p class="muted">Loading metrics...</p>'; accBox.innerHTML = ""; return; }

  const lc = m.loss_curve || [];
  if (lc.length < 2) {
    lossBox.innerHTML = '<p class="muted">No training curve was saved for this model. Run <code>python imdb_demo_apple.py --retrain</code> once to record it.</p>';
  } else {
    const W = 640, H = 250, L = 46, R = 16, T = 16, B = 34;
    const total = m.total_steps || lc[lc.length - 1][0];
    const maxL = Math.max(...lc.map(p => p[1])) * 1.1;
    const X = s => L + (s / total) * (W - L - R);
    const Y = v => T + (1 - v / maxL) * (H - T - B);
    const d = lc.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + " " + Y(p[1]).toFixed(1)).join(" ");
    const area = d + " L" + X(lc[lc.length - 1][0]).toFixed(1) + " " + (H - B) + " L" + X(lc[0][0]).toFixed(1) + " " + (H - B) + " Z";
    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const v = maxL * i / 4, y = Y(v);
      grid += '<line class="grid" x1="' + L + '" x2="' + (W - R) + '" y1="' + y + '" y2="' + y + '"/>' +
              '<text class="ax" x="' + (L - 8) + '" y="' + (y + 4) + '" text-anchor="end">' + v.toFixed(2) + '</text>';
    }
    let marks = "";
    for (let k = 1; k < (m.epochs || 1); k++) {
      const x = X(total * k / m.epochs);
      marks += '<line class="grid" stroke-dasharray="4 4" x1="' + x + '" x2="' + x + '" y1="' + T + '" y2="' + (H - B) + '"/>' +
               '<text class="ax" x="' + (x + 6) + '" y="' + (T + 10) + '">epoch ' + (k + 1) + '</text>';
    }
    lossBox.innerHTML =
      '<svg viewBox="0 0 ' + W + ' ' + H + '" style="width:100%;display:block">' +
      '<defs><linearGradient id="ag" x1="0" y1="0" x2="0" y2="1">' +
      '<stop offset="0" style="stop-color:var(--blue);stop-opacity:.3"/>' +
      '<stop offset="1" style="stop-color:var(--blue);stop-opacity:0"/></linearGradient></defs>' +
      grid + marks +
      '<text class="ax" x="' + L + '" y="' + (H - 10) + '">0</text>' +
      '<text class="ax" x="' + (W - R) + '" y="' + (H - 10) + '" text-anchor="end">' + total + ' steps</text>' +
      '<path class="area" d="' + area + '"/>' +
      '<path class="curve" d="' + d + '"/>' +
      '<circle id="hDot" r="6" style="fill:var(--blue);stroke:var(--surface);stroke-width:3;opacity:0;transition:opacity .15s" pointer-events="none"/>' +
      '<text id="hTip" class="ax" style="opacity:0;fill:var(--text);font-size:12px;font-weight:600" pointer-events="none"></text>' +
      '</svg>';

    const svg = lossBox.querySelector("svg"), path = svg.querySelector(".curve");
    const dot = svg.querySelector("#hDot"), tip = svg.querySelector("#hTip");
    const len = path.getTotalLength();
    path.style.strokeDasharray = len;
    path.style.strokeDashoffset = len;
    path.getBoundingClientRect();
    path.style.transition = "stroke-dashoffset 2s cubic-bezier(.22,1,.36,1)";
    path.style.strokeDashoffset = 0;
    svg.querySelector(".area").classList.add("on");

    svg.onmousemove = e => {
      const r = svg.getBoundingClientRect();
      const x = (e.clientX - r.left) / r.width * W;
      let best = lc[0], bd = 1e9;
      lc.forEach(p => { const dd = Math.abs(X(p[0]) - x); if (dd < bd) { bd = dd; best = p; } });
      dot.setAttribute("cx", X(best[0]));
      dot.setAttribute("cy", Y(best[1]));
      dot.style.opacity = 1;
      tip.textContent = "step " + best[0] + " | loss " + best[1].toFixed(3);
      tip.setAttribute("x", Math.min(X(best[0]) + 12, W - 150));
      tip.setAttribute("y", Y(best[1]) - 14);
      tip.style.opacity = 1;
    };
    svg.onmouseleave = () => { dot.style.opacity = 0; tip.style.opacity = 0; };
  }

  const acc = m.acc_curve || [m.before, m.after];
  accBox.innerHTML = acc.map((a, i) =>
    '<div class="arow"><span>' + (i === 0 ? "Before fine-tuning" : "After epoch " + i) +
    '</span><div class="bar"><i></i></div><b>0.0%</b></div>').join("");
  requestAnimationFrame(() => requestAnimationFrame(() => {
    accBox.querySelectorAll(".arow").forEach((row, i) => {
      const a = acc[i], f = row.querySelector("i"), b = row.querySelector("b");
      f.style.background = i === 0 ? "var(--warn)" : "var(--pos)";
      f.style.width = (a * 100) + "%";
      tween(b, 0, a * 100, 1400, v => b.textContent = v.toFixed(1) + "%");
    });
  }));
}
$("replay").onclick = drawTraining;
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/metrics":
            self._send(200, json.dumps(METRICS))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if self.path != "/predict":
            return self._send(404, json.dumps({"error": "not found"}))
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            text = str(body.get("text", "")).strip()[:MAX_CHARS]
            explain = bool(body.get("explain", True))
            compare = bool(body.get("compare", True))
        except Exception:
            return self._send(400, json.dumps({"error": "invalid request"}))
        if not text:
            return self._send(400, json.dumps({"error": "empty text"}))
        try:
            self._send(200, json.dumps(analyze(text, explain, compare)))
        except Exception as e:
            self._send(500, json.dumps({"error": f"model error: {e}"}))

    def log_message(self, *args):
        pass  # keep the console clean


def serve():
    global TOK, MODEL, BASE, METRICS
    print("Loading models...")
    TOK = AutoTokenizer.from_pretrained(SAVE_DIR)
    MODEL = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR).to(DEVICE).eval()
    try:
        torch.manual_seed(SEED)   # same random head as at the start of training
        BASE = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=2).to(DEVICE).eval()
    except Exception as e:
        BASE = None
        print(f"(Comparison with the untrained head is disabled: {e})")

    metrics_path = os.path.join(SAVE_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            METRICS = json.load(f)

    url = f"http://localhost:{PORT}"
    print(f"\nDemo running at {url}   (Ctrl+C to stop)")
    webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


def report_device():
    """Say clearly whether the GPU is used, and how to fix it if not."""
    if torch.cuda.is_available():
        print(f"GPU in use: {torch.cuda.get_device_name(0)} "
              f"(torch {torch.__version__}, CUDA {torch.version.cuda})")
        return
    print("=" * 66)
    print("GPU NOT in use - PyTorch is running on the CPU.")
    print(f"Installed torch: {torch.__version__}   CUDA build: {torch.version.cuda}")
    if torch.version.cuda is None:
        print("Cause: this is the CPU-only build of PyTorch (pip's default on Windows).")
        print("Fix:")
        print("  1. pip uninstall -y torch")
        print("  2. Open https://pytorch.org/get-started/locally/ and choose")
        print("     Windows + Pip + Python + a CUDA version, then run the command it shows.")
        print("     It looks like: pip install torch --index-url https://download.pytorch.org/whl/cu132")
        print("  3. Run this script again.")
    else:
        print("Cause: this torch supports CUDA but cannot find a working NVIDIA GPU.")
        print("Fix: install or update the NVIDIA driver, then run 'nvidia-smi' to confirm it works.")
    print("=" * 66)


def main():
    report_device()
    if "--retrain" in sys.argv or not os.path.exists(os.path.join(SAVE_DIR, "config.json")):
        train()
    serve()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
