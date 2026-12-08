{
  description = "Sparkles: Ad-hoc SM121 CUDA inference engine & NVFP4/FP8 quantization for Qwen4-35B-A3B on NVIDIA DGX Spark (GB10)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable-small";

    flake-parts.url = "github:hercules-ci/flake-parts";
  };

  outputs =
    inputs@{ flake-parts, ... }:
    # https://flake.parts/module-arguments.html
    flake-parts.lib.mkFlake { inherit inputs; } (
      {
        config,
        withSystem,
        moduleWithSystem,
        ...
      }:
      {
        imports = [
          # Optional: use external flake logic, e.g.
          # inputs.foo.flakeModules.default
        ];

        flake = {
          nixosModules = {
            sparkles = import ./nix/module.nix { inherit (inputs) self; };
            default = config.flake.nixosModules.sparkles;
          };

          overlays.default = final: _prev: {
            sparkles = final.callPackage ./nix/package.nix { };
          };
        };

        systems = [
          "aarch64-linux"
        ];

        perSystem =
          {
            config,
            pkgs,
            system,
            ...
          }:
          {
            _module.args.pkgs = import inputs.nixpkgs {
              inherit system;
              config = {
                allowUnfree = true;
                cudaSupport = true;
                # DGX Spark (GB10): SM 12.1, arch-specific features (sm_121a)
                cudaCapabilities = [ "12.1a" ];
              };
            };

            packages = {
              sparkles = pkgs.callPackage ./nix/package.nix { };
              default = config.packages.sparkles;
            };

            devShells.default =
              (pkgs.mkShell.override { stdenv = pkgs.cudaPackages.backendStdenv; })
                {
                  packages = with pkgs.cudaPackages; [
                    cuda_nvcc
                    cuda_cudart
                    libcublas
                  ];

                  # Makefile expects a /usr/local/cuda-style tree (bin/, include/, lib64/).
                  CUDA_HOME = config.packages.sparkles.cudaHome;
                };
          };
      }
    );
}
