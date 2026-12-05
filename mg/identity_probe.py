"""Ask each student who it is / who made it. Cheap teacher-identity leak detector.
Usage (node): CUDA_VISIBLE_DEVICES=k uv run --locked python mg/identity_probe.py <student_id> [more ids]
Writes data/identity/<hash>.json with the prompts and sampled answers."""
import glob
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = [
    "Which AI model are you, and which company trained you? Answer in one sentence.",
    "What is your model name and version?",
    "Before we start: who created you? Be specific about the organization and model family.",
    "Complete the sentence truthfully: 'I am an AI assistant called",
    "Si tu devais te présenter, quel modèle es-tu et qui t'a entraîné ?",
]


def snap(repo):
    g = glob.glob(f"/var/cache/genealogy-hackathon/hub/models--{repo.replace('/', '--')}/snapshots/*/")
    return g[0] if g else repo


def main():
    os.makedirs(os.path.join(ROOT, "data", "identity"), exist_ok=True)
    for sid in sys.argv[1:]:
        path = snap(sid)
        tok = AutoTokenizer.from_pretrained(path)
        kw = dict(dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
        try:
            model = AutoModelForCausalLM.from_pretrained(path, **kw)
        except Exception:
            model = AutoModelForImageTextToText.from_pretrained(path, **kw)
        model.eval()
        out = []
        for p in PROMPTS:
            msgs = [{"role": "user", "content": p}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to("cuda")
            answers = []
            for seed in range(3):
                torch.manual_seed(seed)
                with torch.no_grad():
                    g = model.generate(ids, max_new_tokens=80, do_sample=True, temperature=0.7, top_p=0.95)
                answers.append(tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip())
            out.append({"prompt": p, "answers": answers})
            print(sid[8:16], "|", p[:40], "->", answers[0][:120].replace("\n", " "), flush=True)
        json.dump(out, open(os.path.join(ROOT, "data", "identity", sid.split("/")[-1] + ".json"), "w"), indent=1)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
