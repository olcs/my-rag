import time, torch
from FlagEmbedding import BGEM3FlagModel
t0 = time.time()
model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
print(f"bge-m3 loaded in {time.time()-t0:.1f}s | cuda={torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    print(f"VRAM allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB (budget 6 GB)", flush=True)
text = ("Principle diagram: 1 = Acoustic microphone, 1a = Microphone sensor, "
        "1c = Electrical cable to the frequency measurement processing system.")
out = model.encode([text], return_dense=True, return_sparse=True, return_colbert_vecs=False)
dense = out["dense_vecs"]; lw = out["lexical_weights"][0]
print("dense vector shape :", dense.shape, "(1024-dim semantic)", flush=True)
print("sparse terms count :", len(lw), "(exact-match lexical)", flush=True)
top = sorted(((model.tokenizer.decode([int(k)]), round(float(v),3)) for k,v in lw.items()), key=lambda x:-x[1])[:8]
print("top sparse terms   :", top, flush=True)
print("PROOF_DONE", flush=True)
