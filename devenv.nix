{
  pkgs,
  inputs,
  ...
}:
{
  overlays = [
    inputs.rust-overlay.overlays.default
    inputs.nsh.overlays.default
  ];

  languages.rust = {
    enable = true;
    toolchainFile = ./rust-toolchain.toml;
  };

  env = {
    RUSTFMT = "${pkgs.rust-bin.nightly."2026-11-08".rustfmt}/bin/rustfmt";
    CC_wasm32_unknown_unknown = "${pkgs.llvmPackages.clang-unwrapped}/bin/clang";
    AR_wasm32_unknown_unknown = "${pkgs.llvmPackages.bintools-unwrapped}/bin/llvm-ar";
  };

  packages = [
    pkgs.taplo
    # Upstream nsh-cli's `check::*` integration tests try to download TypeScript 7 from npm
    # inside the offline Nix sandbox; `doInstallCheck` still verifies `nsh --version`.
    (pkgs.nsh.override { doCheck = false; })
  ];

  scripts.rust-check.exec = ''
    set -euo pipefail
    cd "$DEVENV_ROOT"
    taplo format --check
    cargo fmt --all -- --check
    cargo clippy --locked -p openoppai --no-default-features --all-targets -- -D warnings
    cargo clippy --locked -p openoppai --all-targets -- -D warnings
    cargo clippy --locked -p openoppai --all-features --all-targets -- -D warnings
    cargo clippy --locked -p nsh-openoppai --all-targets -- -D warnings
    cargo clippy --locked -p nsh-openoppai --no-default-features --lib --test physics_and_natupy_e2e -- -D warnings
    cargo test --locked -p openoppai --no-default-features
    cargo test --locked -p openoppai
    cargo test --locked -p openoppai --all-features
    cargo test --locked -p nsh-openoppai
    cargo test --locked -p nsh-openoppai --no-default-features --test physics_and_natupy_e2e
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
  '';
}
