{ pkgs ? import <nixpkgs> {} }:

# Operator-side tools for the RAGL experiment runbook.
# All dependencies come from nixpkgs; nothing is pip-installed or downloaded ad hoc.
pkgs.mkShell {
  name = "ragl-experiment";

  buildInputs = with pkgs; [
    (python3.withPackages (ps: with ps; [ pyyaml minio huggingface-hub pytest ]))
    kubectl
    gettext   # envsubst
    curl
    jq
    openssh
    shellcheck  # lint the phase scripts before a live run
  ];

  shellHook = ''
    export INVENTORY="''${INVENTORY:-${toString ./gpu-inventory.yaml}}"
    # Use the host's CA bundle: it may carry a local TLS-inspection root
    # which the nixpkgs bundle doesn't, so HTTPS from Python would fail verification.
    if [ -f /etc/ssl/certs/ca-certificates.crt ]; then
      export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
      export REQUESTS_CA_BUNDLE=$SSL_CERT_FILE
    fi
    echo "RAGL experiment shell. INVENTORY=$INVENTORY"
  '';
}
