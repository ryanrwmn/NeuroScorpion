#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:-models/qwen2.5-3b-instruct-q4_k_m.gguf}"
LAYERS="${2:-36}"
SESSION="neuroscorpion"

tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" -c "$HOME/projects/NeuroScorpion" \
  "uv run neuroscorpion proxy --model '$MODEL' --layers '$LAYERS'"
tmux split-window -h -t "$SESSION" -c "$HOME/projects/NeuroScorpion" \
  "sleep 2 && uv run neuroscorpion tui"
tmux split-window -v -t "$SESSION:0.0" -c "$HOME/projects/NeuroScorpion" \
  "uv run neuroscorpion gui"
tmux select-pane -t "$SESSION:0.1"
tmux attach -t "$SESSION"
