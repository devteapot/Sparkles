# NixOS module: runs sparkles_server (OpenAI-compatible API) as a systemd service.
{ self }:
{
  config,
  lib,
  pkgs,
  ...
}:
let
  cfg = config.services.sparkles;
  inherit (lib)
    mkEnableOption
    mkOption
    mkIf
    types
    optionals
    ;
in
{
  options.services.sparkles = {
    enable = mkEnableOption "the Sparkles SM121 CUDA inference server";

    package = mkOption {
      type = types.package;
      default = self.packages.${pkgs.stdenv.hostPlatform.system}.default;
      defaultText = lib.literalExpression "sparkles.packages.\${system}.default";
      description = "The sparkles package to use.";
    };

    model = mkOption {
      type = types.str;
      example = "/var/lib/sparkles/models/qwen4_recipe_b_plus_h2.q4gb10";
      description = ''
        Path to the model checkpoint file/directory (`--model`).
        Relative paths are resolved against {option}`services.sparkles.stateDir`.
      '';
    };

    arch = mkOption {
      type = types.str;
      default = "auto";
      description = "Model backend architecture (`--arch`).";
    };

    modelName = mkOption {
      type = types.nullOr types.str;
      default = null;
      description = "Served model ID for /v1/models (`--model-name`). Backend default when null.";
    };

    tokenizerDir = mkOption {
      type = types.nullOr types.str;
      default = null;
      description = "Tokenizer directory (`--tokenizer-dir`). Backend default when null.";
    };

    chatTemplate = mkOption {
      type = types.str;
      default = "auto";
      description = "Jinja .jinja file path, `auto`, `native`, or backend alias (`--chat-template`).";
    };

    host = mkOption {
      type = types.str;
      default = "127.0.0.1";
      description = "Bind address (`--host`).";
    };

    port = mkOption {
      type = types.port;
      default = 8000;
      description = "TCP listen port (`--port`).";
    };

    openFirewall = mkOption {
      type = types.bool;
      default = false;
      description = "Open {option}`services.sparkles.port` in the firewall.";
    };

    maxBatch = mkOption {
      type = types.ints.between 1 32;
      default = 32;
      description = "Max concurrent decode slots (`--max-batch`).";
    };

    maxCtx = mkOption {
      type = types.ints.positive;
      default = 1048576;
      description = "Max context length per request (`--max-ctx`).";
    };

    kvDiskCache = {
      enable = mkEnableOption "the persistent on-disk prefix/KV cache (stored in `<stateDir>/kv-cache`)";
      maxGB = mkOption {
        type = types.ints.positive;
        default = 32;
        description = "Disk budget in GiB (`--kv-disk-max-gb`).";
      };
    };

    stateDir = mkOption {
      type = types.str;
      default = "/var/lib/sparkles";
      description = ''
        Working directory of the service. Backend defaults such as
        `models/qwen4_ple_fp8.bin` are resolved relative to it.
      '';
    };

    extraArgs = mkOption {
      type = types.listOf types.str;
      default = [ ];
      example = [
        "--no-graph"
        "--qwen4-card-defaults"
      ];
      description = "Extra command-line arguments (including backend-specific ones).";
    };

    environment = mkOption {
      type = types.attrsOf types.str;
      default = { };
      description = "Extra environment variables for the service.";
    };
  };

  config = mkIf cfg.enable {
    networking.firewall.allowedTCPPorts = mkIf cfg.openFirewall [ cfg.port ];

    systemd.services.sparkles = {
      description = "Sparkles CUDA inference server";
      wantedBy = [ "multi-user.target" ];
      after = [ "network-online.target" ];
      wants = [ "network-online.target" ];
      inherit (cfg) environment;

      serviceConfig = {
        ExecStart = lib.escapeShellArgs (
          [
            (lib.getExe cfg.package)
            "--model"
            cfg.model
            "--arch"
            cfg.arch
            "--chat-template"
            cfg.chatTemplate
            "--host"
            cfg.host
            "--port"
            (toString cfg.port)
            "--max-batch"
            (toString cfg.maxBatch)
            "--max-ctx"
            (toString cfg.maxCtx)
          ]
          ++ optionals (cfg.modelName != null) [
            "--model-name"
            cfg.modelName
          ]
          ++ optionals (cfg.tokenizerDir != null) [
            "--tokenizer-dir"
            cfg.tokenizerDir
          ]
          ++ optionals cfg.kvDiskCache.enable [
            "--kv-disk-dir"
            "${cfg.stateDir}/kv-cache"
            "--kv-disk-max-gb"
            (toString cfg.kvDiskCache.maxGB)
          ]
          ++ cfg.extraArgs
        );

        WorkingDirectory = cfg.stateDir;
        Restart = "on-failure";
        RestartSec = 10;
        # Model load can take a while (multi-GB weights).
        TimeoutStartSec = "15min";

        DynamicUser = true;
        StateDirectory = mkIf (cfg.stateDir == "/var/lib/sparkles") "sparkles";
        ReadWritePaths = mkIf (cfg.stateDir != "/var/lib/sparkles") [ cfg.stateDir ];
        SupplementaryGroups = [ "video" ];
        LimitMEMLOCK = "infinity";

        # GPU access
        PrivateDevices = false;
        DeviceAllow = [
          "char-nvidiactl"
          "char-nvidia-uvm"
          "char-nvidia"
          "char-nvidia-caps"
        ];
        DevicePolicy = "closed";

        # Hardening
        NoNewPrivileges = true;
        ProtectSystem = "strict";
        ProtectHome = true;
        PrivateTmp = true;
        ProtectKernelTunables = true;
        ProtectKernelModules = true;
        ProtectControlGroups = true;
        RestrictNamespaces = true;
        LockPersonality = true;
        RestrictRealtime = true;
        RestrictAddressFamilies = [
          "AF_UNIX"
          "AF_INET"
          "AF_INET6"
          "AF_NETLINK"
        ];
      };
    };
  };
}
