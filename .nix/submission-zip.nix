# `nix build .#submission` - zips the whole prj/ directory for TUWEL upload.
{
  pkgs,
  prjDir,
  rollout,
}:
pkgs.stdenv.mkDerivation {
  pname = "sfcps-prj-submission";
  version = "1";
  src = builtins.path {
    path = prjDir;
    name = "sfcps-prj-src";
  };

  nativeBuildInputs = [ pkgs.zip ];
  dontConfigure = true;
  dontBuild = true;
  dontFixup = true;

  installPhase = ''
    runHook preInstall
    cp -f --no-preserve=mode "${rollout}/rollout.rrd" ./rollout.rrd
    mkdir -p "$out"
    zip -r "$out/sfcps-prj-submission.zip" . -x '*/__pycache__/*' '*.pyc'
    runHook postInstall
  '';
}
