import numpy as np
rng = np.random.default_rng(0)
a = rng.standard_normal(200000).astype(np.float32)
b = rng.standard_normal(200000).astype(np.float32)
c = rng.standard_normal(200000).astype(np.float32)
s = rng.standard_normal(200000).astype(np.float32)
f = np.float32(np.longdouble(a) * np.longdouble(c) - np.longdouble(b) * np.longdouble(s))
g = np.float32(np.float32(a * c) - np.float32(b * s))
print("fma vs two rounded products differ in %.1f%% of fp32 elements" % (100.0 * float((f != g).mean())))
