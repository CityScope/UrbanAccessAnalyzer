# Installation

Python 3.11 or newer.

```bash
pip install "urbanaccessanalyzer @ git+https://github.com/CityScope/UrbanAccessAnalyzer.git"
```

## Extras

| Extra | For |
|---|---|
| `plot` | maps |
| `h3index` | faster H3 indexing |
| `gpu` | CUDA GPU (CuPy); the CPU is used without it |

```bash
pip install "urbanaccessanalyzer[plot] @ git+https://github.com/CityScope/UrbanAccessAnalyzer.git"
```

## From a clone

```bash
git clone https://github.com/CityScope/UrbanAccessAnalyzer.git
cd UrbanAccessAnalyzer
pip install -e .
```
