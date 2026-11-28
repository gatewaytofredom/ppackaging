# ppackaging

[![CI](https://github.com/gatewaytofredom/ppackaging/actions/workflows/ci.yml/badge.svg)](https://github.com/gatewaytofredom/ppackaging/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ppackaging.svg)](https://pypi.org/project/ppackaging/)
[![Python Versions](https://img.shields.io/pypi/pyversions/ppackaging.svg)](https://pypi.org/project/ppackaging/)
[![License: BSD-2-Clause or Apache-2.0](https://img.shields.io/badge/License-BSD--2--Clause%20%7C%20Apache--2.0-blue.svg)](https://github.com/gatewaytofredom/ppackaging/blob/main/LICENSE)

Drop-in Rust-accelerated replacement for Python's `packaging` library (PEP 440 versions, specifiers, PEP 508 requirements, environment markers, wheel tags, and name normalization).

## Install

```bash
pip install ppackaging
```

Prebuilt wheels are included for Linux, macOS, and Windows (Python 3.9+, no Rust toolchain needed).

## Usage

```python
from ppackaging.version import Version
from ppackaging.specifiers import SpecifierSet
from ppackaging.requirements import Requirement

req = Requirement("requests[security]>=2.28,<3; python_version >= '3.9'")
assert Version("2.31.0") in req.specifier
assert req.marker is not None and req.marker.evaluate()
```

## Performance

| Workload | `packaging` | `ppackaging` (x86-64 AVX2) | `ppackaging` (Apple M4) |
|---|---:|---:|---:|
| Version parse (simple) | 1.02 us | 0.25 us (4.10x) | 0.13 us (2.44x) |
| Version parse (complex) | 3.47 us | 0.49 us (7.02x) | 0.20 us (9.08x) |
| SpecifierSet parse | 3.83 us | 0.75 us (5.13x) | 0.52 us (3.99x) |
| SpecifierSet match | 1.25 us | 0.16 us (7.68x) | 0.10 us (6.12x) |
| Requirement parse | 21.29 us | 1.33 us (15.97x) | 0.85 us (13.57x) |
| Marker parse | 8.93 us | 0.48 us (18.49x) | 0.38 us (12.21x) |
| Marker evaluate | 5.12 us | 0.58 us (8.77x) | 0.38 us (8.21x) |
| Wheel filename parse | 2.73 us | 0.96 us (2.86x) | 0.50 us (3.07x) |

## Under the hood

- Written in Rust (PyO3) with zero external runtime dependencies and runtime SIMD dispatch (AVX2 / SSE2 / ARM64 NEON)
- Compact `cp39-abi3` wheel with PEP 561 type stubs (`py.typed` + `__init__.pyi`)

## License

Dual-licensed under BSD-2-Clause or Apache-2.0.
