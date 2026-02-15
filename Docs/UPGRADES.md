# DiffRhythm2 Upgrades

Documentation of enhancements integrated from the 2026 upgrades scripts, adapted for the project's Flow Matching (CFM) architecture.

---

## Summary

- **Phase 1:** Post-processing pipeline (pitch, beat, harmonic, LUFS)
- **Phase 2:** Dynamic CFG scaling
- **Phase 3:** Instrumental mode (`[start][inst][stop]`)
- **Phase 4:** YAML config loader (`--config`)

---

## Phase 1: Post-Processing

### Module

- `postprocess/config.py` – configuration options
- `postprocess/pipeline.py` – post-processing pipeline
- `postprocess/__init__.py` – exports

### Behavior

- Runs after `decoder.decode_audio()` and before fake stereo
- Uses `decoder.h.sampling_rate`
- Optional stages: pitch, beat, harmonic, LUFS

### CLI

| Flag                     | Description            |
| ------------------------ | ---------------------- |
| `--postprocess`          | Enable post-processing |
| `--postprocess-pitch`    | Pitch stage            |
| `--postprocess-beat`     | Beat stage             |
| `--postprocess-harmonic` | Harmonic stage         |
| `--postprocess-lufs`     | LUFS stage             |

### Example

```
python inference.py ... --postprocess --postprocess-pitch --postprocess-lufs
```

---

## Phase 2: Dynamic CFG

### Module

- `diffrhythm2/dynamic_cfg.py` – CFG scheduling

### Behavior

- CFG scale ramps from `cfg_start` to `cfg_end` over timesteps
- `--cfg-ramp` controls ramp shape: `linear`, `cosine`, `constant_start`, `constant_end`

### CLI

| Flag            | Description                                        | Default |
| --------------- | -------------------------------------------------- | ------- |
| `--dynamic-cfg` | Use dynamic CFG scaling                            | off     |
| `--cfg-start`   | CFG at start of denoising                          | 1.0     |
| `--cfg-end`     | CFG at end of denoising                            | 7.5     |
| `--cfg-ramp`    | Ramp: linear, cosine, constant_start, constant_end | linear  |

### Bug Fix

When `--dynamic-cfg` is used with low `cfg_strength`, the CFG path no longer exits early. The early return `if cfg_strength < 1e-5` was updated so dynamic CFG always runs when enabled.

---

## Phase 3: Instrumental Mode

### Behavior

- With `--instrumental`, lyrics are replaced by `[start][inst][stop]`
- `lyrics` can be omitted in JSONL when using instrumental mode

### CLI

| Flag             | Description                                 |
| ---------------- | ------------------------------------------- |
| `--instrumental` | Use `[start][inst][stop]` instead of lyrics |

### Example

```json
{"audio": "track.wav"}
```

With `--instrumental`, this uses `[start][inst][stop]` as lyrics.

---

## Phase 4: YAML Config

### Module

- `config_loader.py` – load and merge YAML with CLI overrides
- `pipeline_config.yaml` – default pipeline config

### Behavior

- `--config PATH` loads options from YAML
- CLI args override config values

### CLI

| Flag            | Description           |
| --------------- | --------------------- |
| `--config PATH` | Load config from YAML |

### Example

```
python inference.py --config pipeline_config.yaml ...
```

---

## Added / Modified Files

### New

- `postprocess/config.py`
- `postprocess/pipeline.py`
- `postprocess/__init__.py`
- `diffrhythm2/dynamic_cfg.py`
- `config_loader.py`
- `pipeline_config.yaml`

### Modified

- `inference.py` – CLI for postprocess, dynamic-cfg, instrumental, config
- `diffrhythm2/cfm.py` – dynamic CFG integration and low CFG early-return fix

---

*Last updated: 2025-02-14*
