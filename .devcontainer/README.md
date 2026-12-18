# Devcontainers

One image with every toolchain: Rust (+ Bevy system libraries, Vulkan), Python 3.12 via uv,
go-task (as `task`), Node and Claude Code. The root and every module use the same definition;
`task module:new` copies this folder into the module, and `task dev:sync NAME=x` re-copies it after a change.
Edit it here at the root, never inside a module.

## Variants

| Config | Use for | Needs |
| --- | --- | --- |
| `cpu/` | Editing, checks, headless sim, CPU training | Any Docker/Podman (incl. Rancher Desktop) |
| `gpu/` | CUDA training, Bevy windows | Native Docker/Podman on Linux + NVIDIA Container Toolkit, a Wayland or X11 session |

VS Code: "Reopen in Container" and pick a variant. CLI:

```sh
task dev:up                 # VARIANT=cpu by default
task dev:up VARIANT=gpu
task dev:shell
```

## Notes

- Rancher Desktop runs containers in a VM, so `--gpus` doesn't work there; use `cpu/`.
- The GPU variant mounts the host's X11 and Wayland sockets. For X11 you may need `xhost +si:localuser:$USER` on the host.
- PyTorch wheels bring their own CUDA runtime; the container only needs the host driver (injected by the toolkit).
- Claude Code's config and login live in the `robots-claude-config` volume, shared by all containers.
  Run `claude` once inside to log in.
- The cargo registry is cached in the `robots-cargo-registry` volume.
