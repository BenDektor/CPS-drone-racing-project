# `nix build .#rollout` - generates rollout.rrd using rerun_viz.py (Task 2).
{
  pkgs,
  pythonEnv,
  prjDir,
}:
pkgs.stdenv.mkDerivation {
  pname = "sfcps-prj-rollout";
  version = "1";
  src = builtins.path {
    path = prjDir;
    name = "sfcps-prj-src";
  };

  dontConfigure = true;
  dontFixup = true;

  buildPhase = ''
    runHook preBuild
    export HOME="$TMPDIR"
    ${pythonEnv}/bin/python rerun_viz.py --out rollout.rrd
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    mkdir -p "$out"
    cp rollout.rrd "$out/rollout.rrd"
    runHook postInstall
  '';
}
