# Python environment for the drone racing project (prj/).
{ pkgs }:
let
  python = pkgs.python313;
  gymnax = import ./gymnax.nix { inherit pkgs python; };
in
python.buildEnv.override {
  # mlflow and mlflow-skinny both ship bin/mlflow (nixpkgs packaging quirk).
  ignoreCollisions = true;
  extraLibs = with python.pkgs; [
    jax
    optax
    flax
    tqdm
    numpy
    matplotlib
    scipy
    gymnax
    mlflow
    rerun-sdk
    flatbuffers
  ];
}
