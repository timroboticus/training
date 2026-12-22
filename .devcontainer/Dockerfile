FROM mcr.microsoft.com/devcontainers/base:ubuntu26.04

# libgl1 and libglib2.0 are for OpenCV, which YOLO's export in `room:setup` loads.
RUN apt-get update && export DEBIAN_FRONTEND=noninteractive \
    && apt-get install -y --no-install-recommends \
        pkg-config clang mold \
        libwayland-dev libxkbcommon-dev libx11-dev \
        libvulkan1 mesa-vulkan-drivers vulkan-tools \
        libgl1 libglib2.0-0t64 \
    && rm -rf /var/lib/apt/lists/*

RUN sh -c "$(curl --location https://taskfile.dev/install.sh)" -- -d -b /usr/local/bin v3.55.0 \
    && ln -s task /usr/local/bin/go-task

COPY --from=ghcr.io/astral-sh/uv:0.13.16 /uv /uvx /usr/local/libexec/uv/
COPY uv /usr/local/bin/uv
RUN ln -s ../libexec/uv/uvx /usr/local/bin/uvx

RUN arch=$(uname -m) \
    && case $arch in \
        x86_64) sum=4b3f16ecc0fb2062961848ec79443fe1a925be80b9d1f9a6985a4fbd839e357c ;; \
        aarch64) sum=cacd62d3ca19167f6ab9a0aeb571bef7b1da368ef008817f3f40074ffa5aceb0 ;; \
       esac \
    && name=sccache-v0.22.0-$arch-unknown-linux-musl \
    && curl -fsSL -o /tmp/sccache.tar.gz https://github.com/mozilla/sccache/releases/download/v0.22.0/$name.tar.gz \
    && echo "$sum  /tmp/sccache.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/sccache.tar.gz -C /usr/local/bin --strip-components=1 $name/sccache \
    && rm /tmp/sccache.tar.gz

# The workspace's owner differs between hosts, and submodules keep their git folder in the root's.
RUN git config --system --add safe.directory '*'

# Named volumes take the owner of the folder they are mounted on.
RUN mkdir -p /home/vscode/.cache/sccache /home/vscode/.cache/uv /home/vscode/.cache/cargo-target \
    && chown -R vscode:vscode /home/vscode/.cache

ENV RUSTC_WRAPPER=sccache \
    SCCACHE_DIR=/home/vscode/.cache/sccache \
    SCCACHE_CACHE_SIZE=30G \
    CARGO_TARGET_DIR=/home/vscode/.cache/cargo-target \
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=clang \
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C link-arg=-fuse-ld=mold" \
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=clang \
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C link-arg=-fuse-ld=mold" \
    UV_CACHE_DIR=/home/vscode/.cache/uv \
    UV_LINK_MODE=copy \
    ROBOTS_VENV=/home/vscode/.venvs/artifacts

USER vscode
RUN uv python install 3.12
