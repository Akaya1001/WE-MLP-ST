# WE-MLP-ST

Surrogate for one floating IEA 15 MW turbine on the Activefloat platform in 200 m water depth. A small star network predicts
12 targets from the weather and the mooring design: mean power, five structural damage-equivalent loads (DEL), three line DELs
and the mean surge, sway and yaw. Each of the three lines has its own heading, anchor radius, chain diameter and slack factor.
The farm model in [WE-PIG-NN](https://github.com/Akaya1001/WE-PIG-NN) builds on this package.

## Install and predict

```bash
pip install .                 # add [raft], [openfast] or [test] for the optional parts
python -m wemlp predict --ws 11 --ti 6
python -m wemlp predict --ws 9 --wd 45 --ti 8 --design "70:700:0.15:0.45,190:760:0.16:0.5,310:640:0.14:0.4"
```

A design lists heading [deg] : anchor radius [m] : nominal chain diameter [m] : slack factor for three lines.
`d19b_stern` uses the static MoorPy solution as prior, `d20b_stern` (`--raft`) also frequency-domain results.

## Reproduce

All constants are in [`wemlp/config.yml`](wemlp/config.yml); they come from Tables 1, 2, 7 and 64 of the thesis
(numbering of 30 December 2026). To change constants, write only these entries into a file of your own and set the environment variable
`WEMLP_CONFIG` to its path.

You need OpenFAST v3.4.1, TurbSim v2, `pip install .[raft,openfast]` and the
[COREWIND model](https://doi.org/10.5281/zenodo.4322585) (CC BY-NC-ND 4.0, therefore not included). Set `WEMLP_MODEL` to its
folder `OpenFASTModel_v1`. The code reads your copy and writes changed input files; the changes are listed in `config.yml`.

```bash
python -m wemlp decks runs                      # 7,781 cases: <name>.fst and wind/<field>.inp
(cd runs && turbsim wind/<field>.inp && openfast <name>.fst)   # for all fields and cases
python -m wemlp table runs table.npz --raft     # rainflow DELs, means and input features
python -m wemlp train table.npz weights         # five networks
```

7,746 of the planned cases gave usable results (7,077 training, 669 validation). The simulation results are not published.

| File | Content |
|---|---|
| `cases.py` | training plan with all seeds |
| `mooring.py` | MoorDyn file, line features, static equilibrium, segment rule |
| `openfast.py`, `corewind.py` | OpenFAST, TurbSim and ROSCO input files, platform hydrodynamics in the global frame |
| `raft.py` | frequency-domain model: line tension spectra, Dirlik DEL, motions |
| `dataset.py` | OpenFAST output to targets |
| `star.py`, `train.py`, `predict.py` | network, training, ensemble prediction |

## Limits

- Start positions for wind directions other than 0 deg are rotated from the table for 0 deg. They differ from the original runs by
  0.7 m in the median (8 m at most). This affects only the discarded first 600 s.
- `fatpack` is fixed to version 0.7.8. Version 1.3.0 counts the load cycles differently, which changes single line loads by up to 9 %.
- Older model versions, comparison studies and cluster scripts are not included.

MIT licence, see [LICENSE](LICENSE). The network code is derived from [windfarm-gnn](https://github.com/gduthe/windfarm-gnn).
