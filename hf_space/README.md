---
title: Who should this account follow
emoji: "\U0001F517"
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Who should this account follow?

Friend recommendation as link prediction on a directed follower graph: pick an account, see
its neighbourhood and the model's suggested follows.

Portfolio demo on an anonymised sample graph. The first load after a pause is slow: the
Space has to start and download the model.

Settings (Space > Settings > Variables and secrets):

| name | kind | value |
|---|---|---|
| `FBLP_BUNDLE_REPO` | variable | the Hugging Face model repository that holds the serving bundle |
| `HF_TOKEN` | secret | only if that repository is private: a token that can read it |
