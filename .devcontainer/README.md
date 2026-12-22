# Devcontainers

One image with every toolchain: Rust (+ Bevy system libraries, Vulkan, sccache and mold), Python 3.12 via uv,
go-task (also as `task`), Node and Claude Code. With it, a computer needs only git, Docker or Podman, and the
devcontainer CLI or VS Code. The root and every module use the same definition; `go-task module:new` copies
this folder into the module, and `go-task dev:sync NAME=x` re-copies it after a change. Edit it at the root,
never inside a module.

## Start

1. `scripts/install-host.sh` (at the root) installs git, Docker and the devcontainer CLI where they are
   missing, and the NVIDIA Container Toolkit where there is an NVIDIA card. It asks before each sudo
   step; `--dry-run` only shows what it would do.
2. Start the container and work in it:

```sh
scripts/dev.sh up              # cpu by default; scripts/dev.sh up gpu
scripts/dev.sh shell
scripts/dev.sh check           # go-task check for the root, every module and the example
```

With go-task on the host, `go-task dev:up`, `dev:shell` and `dev:check` (`VARIANT=gpu`) do the same.
In VS Code: "Reopen in Container" and pick a variant.

A module cloned on its own opens the same way, with the devcontainer CLI:

```sh
devcontainer up --workspace-folder . --config .devcontainer/cpu/devcontainer.json
devcontainer exec --workspace-folder . --config .devcontainer/cpu/devcontainer.json go-task check
```

A module inside the root's checkout keeps its git folder in the root's, so open the root there, not the module.

## Variants

| Config | Use for | Needs |
| --- | --- | --- |
| `cpu/` | Editing, checks, headless sim, the cameras (Vulkan on the processor), CPU training | Any Docker/Podman (incl. Rancher Desktop) |
| `gpu/` | CUDA training, Bevy windows | Native Docker/Podman on Linux + NVIDIA Container Toolkit, a Wayland or X11 session |

## Notes

- Rancher Desktop, and Docker Desktop on Linux and macOS, run containers in a virtual machine that has no graphics
  card: `--gpus` fails there with "no known GPU vendor found". Use `cpu/`. Give that machine room: compiling the
  simulator needs about 4 GB besides whatever else runs in it (a Kubernetes cluster takes 5).
- In `cpu/` the cameras render with Mesa's llvmpipe: right, but slow.
- The GPU variant mounts the host's X11 and Wayland sockets. For X11 you may need `xhost +si:localuser:$USER` on the host.
- PyTorch wheels bring their own CUDA runtime; the container only needs the host driver (injected by the toolkit).
- Caches live in volumes shared by all the containers: `robots-cargo-registry`, `robots-cargo-target` (Cargo's
  `target`), `robots-sccache` and `robots-uv-cache`. Claude Code's config and login live in `robots-claude-config`;
  run `claude` once inside to log in.
- The container keeps its Python environments on its own disk, in `~/.venvs`, not in each module's `.venv`:
  Rancher Desktop's mount can't follow a venv's links, and the host keeps its own `.venv` in the same checkout.
  `uv` in the image is a small wrapper that does this; the root's `artifacts/venv` is `~/.venvs/artifacts` there.
  A new container makes them again, from the `robots-uv-cache` volume.
- Rust links with mold and compiles through sccache, set by environment variables in the image only.
