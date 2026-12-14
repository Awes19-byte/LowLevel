"""How fast is online tokenisation? (Lesson 27, question O2)

Trains a byte-level BPE tokenizer (HF `tokenizers`, Rust) on local text, then measures encode throughput
on ONE CPU thread and on all threads. Compare the result with what a training node consumes:
Kolibri-1 runs ~16.5k tokens/s per GPU -> 8 x 16.5k = 132k tokens/s per 8-GPU node.

Run:  python Training/T27_packing/tok_throughput.py [--mb 8] [--vocab 32000]
The thread count is fixed per process (RAYON_RS_NUM_CPUS), so the script re-runs itself for each setting.
"""
import argparse, glob, json, os, subprocess, sys, sysconfig, time


def corpus(mb):
    """~mb MB of local text: Python stdlib sources (code + docstrings) and, if present, licence prose."""
    files = sorted(glob.glob(os.path.join(sysconfig.get_paths()["stdlib"], "**", "*.py"), recursive=True))
    files += sorted(glob.glob("/usr/share/common-licenses/*"))
    out, n = [], 0
    for f in files:
        try:
            t = open(f, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        for i in range(0, len(t), 2000):              # ~2 KB "documents"
            out.append(t[i:i + 2000]); n += len(out[-1])
        if n >= mb * 1e6:
            break
    return out


def measure(mb, vocab, threads):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    docs = corpus(mb)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(docs[: len(docs) // 2], trainers.BpeTrainer(vocab_size=vocab, show_progress=False))
    test = docs[len(docs) // 2:]                       # encode text the tokenizer was not trained on
    nbytes = sum(len(d.encode()) for d in test)
    tok.encode_batch(test[:200])                       # warm-up
    t0 = time.perf_counter(); enc = tok.encode_batch(test); dt = time.perf_counter() - t0
    ntok = sum(len(e.ids) for e in enc)
    return dict(threads=threads, MB=nbytes / 1e6, tokens=ntok, bytes_per_token=nbytes / ntok,
                MB_per_s=nbytes / dt / 1e6, Mtok_per_s=ntok / dt / 1e6)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=float, default=8); ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--child", type=int, default=0)
    a = ap.parse_args()
    if a.child:
        print(json.dumps(measure(a.mb, a.vocab, a.child))); sys.exit()
    for th in (1, os.cpu_count()):
        env = dict(os.environ, RAYON_RS_NUM_CPUS=str(th), TOKENIZERS_PARALLELISM="true")
        r = json.loads(subprocess.check_output([sys.executable, __file__, "--mb", str(a.mb), "--vocab",
                                                str(a.vocab), "--child", str(th)], env=env).decode().strip().splitlines()[-1])
        print(f"{r['threads']:>3} thread(s): {r['MB_per_s']:6.2f} MB/s  {r['Mtok_per_s']:5.2f} M tokens/s  "
              f"({r['bytes_per_token']:.2f} B/token, {r['MB']:.1f} MB encoded)")
    print("Kolibri node demand: 8 GPUs x 16.5k tok/s = 0.132 M tokens/s")
