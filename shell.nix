{
  pkgs ? import <nixpkgs> { },
}:

let
  python = pkgs.python312.withPackages (ps: [
    ps.tkinter
    ps.pip
  ]);
in
pkgs.mkShell {
  name = "nhrl-pose-env";

  buildInputs = [
    python
    pkgs.stdenv.cc.cc.lib
    pkgs.zlib
    pkgs.libGL
    pkgs.glib
  ];

  shellHook = ''
    export LD_LIBRARY_PATH=${pkgs.stdenv.cc.cc.lib}/lib:${pkgs.zlib}/lib:${pkgs.libGL}/lib:${pkgs.glib.out}/lib:$LD_LIBRARY_PATH

    if [ ! -d .venv ]; then
      echo "Setting up .venv (first run only) ..."
      python -m venv --system-site-packages .venv
      source .venv/bin/activate
      pip install --upgrade pip

      pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
      pip install ultralytics roboflow

      pip uninstall -y opencv-python opencv-python-headless
      pip install opencv-python-headless

      # Optional: only if you want to export/run OpenVINO models
      pip install openvino
    else
      source .venv/bin/activate
    fi

    echo ""
    echo "nhrl-pose-env ready (CPU-only)"
    echo "Python: $(python --version)"
    echo "  yolo pose train data=data/data.yaml model=yolo26n-pose.pt epochs=100 imgsz=640 device=cpu"
  '';
}
