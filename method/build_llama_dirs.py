import glob, json, os, shutil
from safetensors import safe_open
BASE = glob.glob(os.path.expanduser("~/work/hf/models--unsloth--Llama-3.3-70B-Instruct/snapshots/*/"))[0]
for id in ["fe289b95ac2a4133860f62031ced63dd", "9a2b75d6dcc04919a639de6852baf72b", "fb32c4371e56488fae7d798ec19ab2cd"]:
    snap = glob.glob(f"/var/cache/genealogy-hackathon/hub/models--henryac--{id}/snapshots/*/")[0]
    d = os.path.expanduser(f"~/work/llama_dirs/{id}"); os.makedirs(d, exist_ok=True)
    wm, total = {}, 0
    for f in sorted(glob.glob(snap + "weights-*.safetensors")):
        n = os.path.basename(f)
        with safe_open(f, "pt") as s:
            for k in s.keys():
                assert k not in wm; wm[k] = n
                sl = s.get_slice(k); sh = sl.get_shape(); c = 1
                for x in sh: c *= x
                total += 2 * c
        if not os.path.lexists(f"{d}/{n}"): os.symlink(os.path.realpath(f), f"{d}/{n}")
    json.dump({"metadata": {"total_size": total}, "weight_map": wm}, open(f"{d}/model.safetensors.index.json", "w"), indent=1)
    for c in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"]:
        shutil.copy(BASE + c, d)
    base_keys = set(json.load(open(BASE + "model.safetensors.index.json"))["weight_map"])
    print(id, len(wm), "missing", base_keys - set(wm), "extra", set(wm) - base_keys, "GB", total / 1e9)
