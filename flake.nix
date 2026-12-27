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
        submission = import ./.nix/submission-zip.nix {
          inherit pkgs;
          prjDir = ./.;
        };
      in
      {
        packages = {
          inherit submission;
          default = submission;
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
