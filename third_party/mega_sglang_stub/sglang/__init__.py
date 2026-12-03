"""A stand-in for the SGLang import surface the mega perf harness touches.

This tree is first on PYTHONPATH when the vendored sgl_nvidia_mega is measured
without the SGLang framework. Everything it does not define fails loudly, so the
demand set stays visible instead of silently growing.
"""

#: Set on the stub only: the runner asserts this is the sglang that got imported.
MEGA_STUB = True

#: Module paths this tree provides. Anything else is a real framework dependency.
PROVIDED = ("sglang.srt.layers.quantization.fp8_utils",)


def __getattr__(name):
    raise AttributeError(
        f"the mega sglang stub has no {name!r}; it provides {list(PROVIDED)}. "
        "Add the symbol here (forwarding to flashinfer or torch), or run the arm "
        "that needs it in the full SGLang environment."
    )
