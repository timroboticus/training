# training

TODO: one paragraph on what this module does.

## Public API

Everything other modules and users may rely on. If it's not listed here, it's internal.

- TODO

## Usage

```sh
uv add "training @ git+<repo url>@v0.1.0"
```

## Development

```sh
task sync                       # CPU-only deps
task sync EXTRAS="--extra cuda" # with CUDA torch
task check                      # ruff, pyright, pytest
```
