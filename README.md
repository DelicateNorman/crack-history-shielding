# How much can the old crack path shield the tip?

Xinglang Zhang (Independent Researcher) and Zhiqing Cui (HKUST), equal proposers (50% each), including equal supervision and computational resources. 19 December 2026 UTC.

[19-page proof for review](proof.pdf) · [source](proof.md) · [research log](log.md) · [38 selected research tool events](trace.jsonl)

A traction-free crack approaches the inner bore of an annulus carrying a unit screw mismatch. The last segment and starting point are fixed. Which old path maximally reduces the driving force at the first order sensitive to history? We prove the single-turn optimizer at quadratic order and ask if it remains optimal at full slope.

![Three paths and their effect on capacity](paths.png)

## Reproduction

Tested with CPython 3.12.3, python-flint 0.9.0, SciPy 1.18.1 and NumPy 2.5.5.

```sh
python -B verify.py
python -B audit.py
```

- [Outward bounds](check_output.txt): mesh parameter, history signs, amplitude (0 for Q, 1 for D), **lower and upper trials separately**. The rigorous variational value lies between these bounds. The code rejects a trace error and an unclosed path. The history input of the checker is for equal cells with slopes ±1 only; the actual optimization allows any slope in the closed interval.
- [Independent numerical checks](audit_output.txt): the limiting sine-series quadratic form, sign enumeration and direct computations in a finite-gap cylinder with triangular elements. Mesh outputs are diagnostic. For each mesh parameter N, the columns use log gaps 1/6, 1/12 and 1/N. No error bound for the finite-gap solves is assumed.
- See §§4–7 for the tip derivative and reduction, §§8–13 for the quadratic optimizer, §§14–15 for finite-amplitude bounds and compactness, §§16–18 for continuum certificates and diagnostics. None of these checks asserts global optimality of the single turn at unit slope.

To rebuild the diagram and PDF use Matplotlib 3.11.2, Pandoc, pdfLaTeX and the packages in [layout.tex](layout.tex):

```sh
python -B figure.py
pandoc proof.md -o proof.pdf -H layout.tex --pdf-engine=pdflatex -V geometry:margin=0.91in -V papersize:a4 -V fontsize=11pt -V colorlinks=true -V fontfamily=newtxtext
```

OpenAI Codex (gpt-6.3-astra xhigh) assisted research, derivation, code and writing. Original text and data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original code: [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0). Source excerpts retain their original attribution.
