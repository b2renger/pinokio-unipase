module.exports = {
  requires: {
    bundle: "ai"
  },
  run: [
    // Clone the UniPASE repository
    {
      when: "{{!exists('app')}}",
      method: "shell.run",
      params: {
        message: [
          "git clone https://github.com/xiaobin-rong/unipase app",
        ]
      }
    },
    // Install python dependencies
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "app",
        message: [
          "uv pip install -r ../requirements.txt",
          // only espnet2's TFGridNet base classes are needed; its full dependency tree is huge
          "uv pip install espnet==202511 --no-deps"
        ]
      }
    },
    // Install torch for the current platform
    {
      method: "script.start",
      params: {
        uri: "torch.js",
        params: {
          venv: "env",
          path: "app",
        }
      }
    },
    // Download the pretrained checkpoints (Vocoder_WavLM-L24.pt is evaluation-only and skipped)
    {
      method: "hf.download",
      params: {
        path: "app",
        _: ["Xiaobin-Rong/unipase", "DeWavLM-Omni.pt", "Adapter.pt", "Vocoder_DWO-L1.pt", "PostNet.pt"],
        "local-dir": "ckpt"
      }
    }
  ]
}
