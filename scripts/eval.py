"""Run: python -m scripts.eval path/to/Sound.pdf (server not required)"""

import json
import sys
import numpy as np
from app import chunker, config as C, extract, images, llm, rag

pdf = sys.argv[1]
pages = extract.extract_pages(pdf)
chunks = chunker.chunk_pages(pages)
vecs = np.vstack(
    [
        llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]])
        for i in range(0, len(chunks), 16)
    ]
)
items = images.load_images()
iv = images.build_image_index(items)

ok_ans = ok_img = ok_kw = kw_total = 0
with open("tests/golden.json", "r", encoding="utf-8") as f:
    gold = json.load(f)

print(f"Config: MIN_SIM={C.MIN_SIM} IMG_MIN_SIM={C.IMG_MIN_SIM} TOP_K={C.TOP_K} chunks={len(chunks)}")
print(f"{'question':55} top   grounded image    kw  status")
for g in gold:
    r = rag.answer(g["q"], chunks, vecs)
    img = images.pick_image(g["q"], r["answer"], items, iv, r["grounded"])
    iid = img["id"] if img else None
    a_ok = (not r["grounded"]) if g.get("expect_refusal") else r["grounded"]
    i_ok = iid == g["expect_image"]
    exp_words = g.get("expect_words", [])
    if exp_words:
        kw_total += 1
        w_ok = all(w.lower() in r["answer"].lower() for w in exp_words)
        ok_kw += w_ok
        kw_str = "OK" if w_ok else "MISS"
    else:
        w_ok = True
        kw_str = "-"
    ok_ans += a_ok
    ok_img += i_ok
    status = "OK" if (a_ok and i_ok and w_ok) else "CHECK"
    print(
        f"{g['q'][:54]:55} {r['top_score']:.3f} {str(r['grounded']):8} {str(iid):8} {kw_str:4} {status}"
    )
print(
    f"answer-gating {ok_ans}/{len(gold)} | image {ok_img}/{len(gold)} | expect-words {ok_kw}/{kw_total}"
)
