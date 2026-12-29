# STGAT-MARL Real-Repo Multi-PR Replay Benchmark Report

- **Repository:** `C:\Users\Acer\Desktop\Dekstop\Work\STAG-MARL`
- **Episodes Evaluated:** 3 (8 tasks/episode, 2 developers)
- **OR-Tools CP-SAT Exact Lower Bound:** `67.2 hrs`

## Policy Comparison on Mined Git History

| Policy | Mean Makespan (hrs) | Optimality Gap vs CP-SAT | Mean Conflicts | Mean Regressions |
| :--- | :---: | :---: | :---: | :---: |
| **CPM** | 131.0 | +94.94% | 0.0 | 28.0 |
| **LPT** | 127.0 | +88.99% | 0.0 | 29.0 |
| **SPT** | 140.67 | +109.33% | 0.0 | 26.33 |
| **MSF** | 131.0 | +94.94% | 0.0 | 28.0 |
| **Random** | 141.67 | +110.81% | 0.0 | 27.33 |
| **STGAT-MAPPO** | 150.0 | +123.21% | 0.0 | 102.33 |

## STGAT Predictive Accuracy on Real Commit Delays

- **Delay RMSE:** `3.1985 hrs`
- **Critical Path Accuracy:** `52.2%` (23 tasks)
