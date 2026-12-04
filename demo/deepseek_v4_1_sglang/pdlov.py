from pathlib import Path
p = Path('demo/deepseek_v4_1_sglang/run_e2e40.sh')
s = p.read_text()
old = "--warmup ${WARMUP:-0} --pdl 0 --flush-l2-mb 0"
new = "--warmup ${WARMUP:-0} --pdl ${EPDL:-0} --flush-l2-mb 0"
assert s.count(old) == 1
p.write_text(s.replace(old, new))
print("patched")
