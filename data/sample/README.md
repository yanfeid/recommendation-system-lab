# Generated sample

The working copy contains a generated `data/generated/` dataset. It is intentionally excluded from Git because the Parquet files are deterministic build artifacts.

Recreate it with:

```bash
uv run recsys-lab generate --config configs/local.yaml
```

The default profile produces 1,000 users, 100 merchants, 5,000 items, 25,000 recommendation requests, 250,000 impression rows, expanded interaction events, and delayed transaction outcomes. Change the scale in a copy of `configs/local.yaml`; never point `scale_15m.yaml` at a laptop filesystem.
