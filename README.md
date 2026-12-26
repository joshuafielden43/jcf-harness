# JCF Deterministic Harness (`v1.27.0`)

Auto-published from `Infrastructure/claude-harness` for both **Claude Code / claude.ai** and **Antigravity (local + Hosted Remote Agents)**.

## One-Time `claude.ai` Auto-Sync Setup

1. Open `https://claude.ai/customize/plugins`.
2. Click **Add marketplace** -> **GitHub** -> `joshuafielden43/jcf-harness`.
3. Leave **Auto-sync** enabled and install `jcf-harness`.

## Antigravity Hosted Remote Agents Setup

- Install `joshuafielden43/jcf-harness` as a plugin (uses root `plugin.json` + `hooks.json`), **or**
- In a Remote Agent `/env-setup` script, clone this repo into `~/.gemini/config/plugins/jcf-harness`.
