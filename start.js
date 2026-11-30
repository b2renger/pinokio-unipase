module.exports = {
  daemon: true,
  run: [
    {
      method: "shell.run",
      params: {
        venv: "app/env",
        env: { },
        message: [
          "python webui.py",
        ],
        on: [{
          event: "/(http:\\/\\/[0-9.:]+)/",
          done: true
        }]
      }
    },
    {
      method: "local.set",
      params: {
        url: "{{input.event[1]}}"
      }
    }
  ]
}
