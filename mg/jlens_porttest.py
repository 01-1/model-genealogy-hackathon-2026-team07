"""Exactness test of the targeted-row estimator against the reference jlens.fitting.jacobian_for_prompt, on a random 4-layer
GPT-2 (real attention, so cross-position terms matter). Checks rows_vjp == C @ J_reference."""
import sys, os, torch
sys.path.insert(0, os.path.expanduser("~/work/celene/ext/jacobian-lens"))
from jlens.fitting import jacobian_for_prompt
from transformers import GPT2Config, GPT2Model
torch.manual_seed(0); D = 24; SEQ = 40; SKIP = 16
m = GPT2Model(GPT2Config(n_layer=4, n_embd=D, n_head=3, vocab_size=50, n_positions=64)).eval()
for p in m.parameters(): p.requires_grad_(False)
ids = torch.randint(0, 50, (1, SEQ), generator=torch.Generator().manual_seed(1))
class Wrap:
    n_layers = 4; d_model = D; layers = m.h; tokenizer = None
    def encode(self, text, *, max_length=128): return ids
    def forward(self, i): return m(input_ids=i, use_cache=False)
    def unembed(self, r): return r
SRC = [0, 1, 2]; TGT = 3
J, seq, nv = jacobian_for_prompt(Wrap(), "x", SRC, dim_batch=4, max_seq_len=64)
K = 7; C = torch.randn(K, D); acts = {}; GR = {"root": None}
def mk(i):
    def hook(mod, inp, o):
        t = o if torch.is_tensor(o) else o[0]
        if GR["root"] == i: t.requires_grad_(True)
        acts[i] = t
    return hook
hs = [m.h[i].register_forward_hook(mk(i)) for i in SRC + [TGT]]
bsz = 3; GR["root"] = SRC[0]; tmp = {l: torch.zeros(K, D) for l in SRC}; FR = torch.arange(K)
with torch.enable_grad():
    m(input_ids=ids.expand(bsz, -1), use_cache=False)
    tgt = acts[TGT]; srcs = [acts[l] for l in SRC]
    for k0 in range(0, len(FR), bsz):
        idx = FR[k0:k0 + bsz]; nb = len(idx); cot = torch.zeros_like(tgt)
        cot[:nb, SKIP:SEQ - 1, :] = C[idx][:, None, :]
        grads = torch.autograd.grad(tgt, srcs, cot, retain_graph=(k0 + bsz < len(FR)))
        for l, gr in zip(SRC, grads): tmp[l][idx] = gr[:nb, SKIP:SEQ - 1].float().mean(1)
for l in SRC:
    ref = C @ J[l]; err = float((tmp[l] - ref).abs().max()); print("layer", l, "max |rows_vjp - C@J_ref| =", f"{err:.2e}", "| ref scale", f"{float(ref.abs().mean()):.3f}", "| ||J-I||", f"{float((J[l] - torch.eye(D)).norm()):.3f}")
