from pathlib import Path
p = Path('include/mirage/static_megakernel/core.cuh')
s = p.read_text()
old = "constexpr int XFLAG_N = 32; // the post's tasks (hc_post_combine: 4 parts x T)\n"
new = ("// the post's tasks: hc_post_combine runs 4 parts of the hidden per token, so the word count\n"
       "// follows the graph's token count. 32 is the T=8 value this was developed on.\n"
       "constexpr int XFLAG_N = 4 * T;\n")
assert s.count(old) == 1
p.write_text(s.replace(old, new))

q = Path('demo/deepseek_v4_1_sglang/dsv41_static_layer.py')
t = q.read_text()
a = '    w["xflag"] = torch.zeros(32, dtype=torch.int32, device=w["x_out"].device)\n'
b = '    w["xflag"] = torch.zeros(max(32, 4 * T), dtype=torch.int32, device=w["x_out"].device)\n'
assert t.count(a) == 1
q.write_text(t.replace(a, b))
print("patched")
