# gymnax isn't in nixpkgs; package the pure-Python wheel from PyPI directly.
{ pkgs, python }:
python.pkgs.buildPythonPackage rec {
  pname = "gymnax";
  version = "1.1.0";
  format = "wheel";

  src = pkgs.fetchurl {
    url = "https://files.pythonhosted.org/packages/be/f5/ed5e2f0f0144f9cafb639e16f2213954f3c47a221d46e269a62c615a8d44/gymnax-1.1.0-py3-none-any.whl";
    sha256 = "04shan1ks0mqximvbw6i0w1h4pglxns70pv8vra9zcd58zw339r2";
  };

  dontCheckManifest = true;
  # Upstream pins jax<0.12 and gymnasium<1.4; nixpkgs ships newer, compatible releases.
  dontCheckRuntimeDeps = true;

  propagatedBuildInputs = with python.pkgs; [
    jax
    flax
    gymnasium
    matplotlib
    seaborn
  ];

  pythonImportsCheck = [ "gymnax" ];

  meta = with pkgs.lib; {
    description = "JAX-based reinforcement learning environment library";
    homepage = "https://github.com/RobertTLange/gymnax";
    license = licenses.asl20;
  };
}
