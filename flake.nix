{
  description = "Drone racing project (prj/): JAX/RL stack + TUWEL submission zip";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs =
    { self, nixpkgs, flake-utils, ... }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        pythonEnv = import ./.nix/python-env.nix { inherit pkgs; };
        rollout = import ./.nix/rollout.nix {
          inherit pkgs pythonEnv;
          prjDir = ./.;
        };
        submission = import ./.nix/submission-zip.nix {
          inherit pkgs rollout;
          prjDir = ./.;
        };
        task2App = pkgs.writeShellApplication {
          name = "task2";
          text = ''
            if [[ ! -f rerun_viz.py ]]; then
              echo "Error: rerun_viz.py not found in current directory ($PWD)." >&2
              exit 1
            fi
            exec ${pythonEnv}/bin/python rerun_viz.py "$@"
          '';
        };
      in
      {
        packages = {
          inherit rollout submission;
          default = submission;
        };

        apps = {
          task2 = {
            type = "app";
            program = "${task2App}/bin/task2";
          };
        };

        devShells.default = pkgs.mkShell {
          packages = [
            pythonEnv
            pkgs.uv
          ];
        };
      }
    );
}
