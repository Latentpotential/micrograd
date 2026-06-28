# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A scalar-valued reverse-mode autodiff engine (a micrograd implementation) plus a small PyTorch-like neural-network library built on top of it. Every number is wrapped in a `Value` node; operations build a DAG, and `.backward()` walks it in reverse-topological order to accumulate gradients.

## Commands

Run from the repository root (imports like `from micrograd.engine import Value` are resolved as an implicit namespace package — there are no `__init__.py` files, so the CWD must be the repo root).

```bash
python -m pytest test/ -v            # run the test suite
python -m pytest test/test_engine.py::test_sanity_check   # run a single test
```

`pytest` and `torch` must be installed; the tests cross-check gradients against PyTorch. The notebook additionally needs `graphviz` (and the `graphviz` system binary) for visualization. There is no build step, lint config, or requirements file.

## Architecture

- **[micrograd/engine.py](micrograd/engine.py)** — the `Value` class. Each `Value` stores `data`, `grad` (accumulated, starts at 0), the set of parent nodes `_prev`, and a closure `_backward` that pushes its output gradient onto its inputs' `.grad`. Operators (`__add__`, `__mul__`, `__pow__`, `relu`, `exp`, `tanh`, and reflected/derived ops like `__rmul__`, `__truediv__`, `__neg__`, `__sub__`) each construct a new `Value` and install its local-derivative `_backward`. `backward()` builds the topological order via DFS, seeds `self.grad = 1.0`, then calls each node's `_backward` in reverse.

- **[micrograd/nn.py](micrograd/nn.py)** — `Module` base (provides `zero_grad`/`parameters`), and `Neuron` → `Layer` → `MLP` built only from `Value`. `MLP(nin, nouts)` makes all layers ReLU except the last (linear output). Training loop pattern: forward, compute loss as a `Value`, `zero_grad()`, `loss.backward()`, then nudge each `p` in `parameters()` by `-lr * p.grad`.

- **[trace_graph.ipynb](trace_graph.ipynb)** — graphviz visualization of the computation DAG (`trace`/`draw_dot`). `gout`/`gout.svg` are rendered outputs.

## Conventions / gotchas

- Gradients **accumulate** (`+=`) and are never auto-reset; call `zero_grad()` (or manually reset `.grad`) between backward passes or gradients compound across iterations.
- `__pow__` only supports a constant int/float exponent (asserts `self.data` is a number); the exponent must not be a `Value`.
- `tanh` is implemented in terms of `exp`, so it has no dedicated `_backward` — its gradient flows through the composed `exp`/`add`/`div` nodes.
