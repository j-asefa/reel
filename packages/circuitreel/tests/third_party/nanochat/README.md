Unmodified copies of `nanochat/{__init__,gpt,flash_attention,common,optim}.py` from
https://github.com/karpathy/nanochat at commit `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`
(2026-07-03, fetched 2026-11-21), MIT License (see LICENSE). `gpt.py` imports the other
three; nothing else of nanochat is needed. Vendored so the nanochat adapter is tested
against the real attention code, including its SDPA fallback for sliding windows.
