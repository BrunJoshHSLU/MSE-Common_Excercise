# Mehdi · Portfolio MPC

The goal is to make 25 homes follow an hourly district electricity target while keeping residents comfortable. Vermont is a winter heating case with a 20–24 °C comfort band. Texas is a summer cooling case with a 22–26 °C band. Each hour the controller plans ahead, applies its first action and updates the plan when new measurements arrive.

## How the controller evolved

1. **Start with the thermostat and batteries.** I ran the shared thermostat with idle batteries to measure how each home used electricity and how its indoor temperature changed. My first model predictive controller (MPC) used batteries to shift grid demand while the thermostat controlled comfort. In the January simulation, heating alone used more electricity than the district target allowed over the month. Moving battery energy between hours could address timing, but closing that energy gap also required changing heating decisions.
2. **Plan heat pumps and batteries together.** My first joint controller simulated 18 candidate plans over 12 hours. Each home had its own temperature model and starting pump command, but each plan tried a shared adjustment across the homes. Checking individual homes revealed where that approach struggled. A district could track its target while particular homes stayed too cold or too warm.
3. **Use feedback where the forecasts missed.** I tested more detailed temperature models, but they did not consistently improve forecasts across the validation weeks. In Vermont, adjusting heating from each home's measured temperature and recent trend reduced cold hours. In Texas, I combined that feedback with battery scheduling by dynamic programming, then added early cooling for homes warming toward the afternoon limit. This reduced July median discomfort from 70.47 to 32.19 K·h.
4. **Build on Joshua’s centralized MPC.** Joshua’s quadratic program could choose each home’s pump power and battery action independently while coordinating all 25 homes against one target. I reused his optimizer, building models and equipment constraints, then tested which of my feedback and forecasting ideas helped within that framework. [Joshua’s implementation](../Joshua/mpc_controller.py)
   - **Vermont.** The final controller plans 14 hours ahead. It uses measured errors to correct each home’s electricity and temperature forecasts, including temperature errors that recur at the same hour. This improved district tracking, though homes spent more time below 20 °C than with Joshua’s controller.
   - **Texas.** The final controller plans 24 hours ahead. To estimate plug and hot-water demand, it gives more weight to recent observations from the same hour on comparable weekdays or weekends. It retains Joshua’s temperature model and jointly optimizes cooling and batteries. A separate correction for uncertainty at the electricity meter was tested and received zero weight in the selected version.

## Test-month results

I compared ten hybrid configurations per climate on January (Vermont) and June (Texas). I selected the lowest tracking error among configurations with training median discomfort at or below 15 K·h in Vermont and 5 K·h in Texas. February and July were then scored in full, including simulator warm-up. These months had already been examined during earlier development. Joshua’s rows below come from rerunning his final configurations in the same environment.

| Climate and test month | Controller | NMBE (%) | CV-RMSE (%) | Median discomfort (K·h) | Exceedance (%) |
|---|---|---:|---:|---:|---:|
| Vermont · February | My earlier 12-hour MPC | +40.03 | 56.60 | 83.53 | 16.40 |
| | Joshua’s centralized MPC | +33.28 | 43.89 | 15.27 | 4.89 |
| | My final hybrid | +31.83 | **43.00** | 20.81 | 7.64 |
| Texas · July | My earlier 12-hour MPC | −3.10 | 30.94 | 32.19 | 14.05 |
| | Joshua’s centralized MPC | +3.90 | 16.78 | 1.95 | 0.87 |
| | My final hybrid | +3.27 | **15.99** | 1.96 | 0.88 |

Both hybrids improved hourly tracking. **Texas had the clearest gain.** Only two additional building-hours fell outside the comfort band compared with Joshua’s run, across 18,600 building-hours. In Vermont the trade-off was larger. The hybrid added 462 out-of-band building-hours, and 23 of 25 homes accumulated more discomfort.

**NMBE** measures signed energy bias. Positive values mean excess import. **CV-RMSE** measures hourly tracking error as a percentage of mean target demand. **Median discomfort** is the middle home’s accumulated degree-hours outside the band. **Exceedance** is the percentage of all building-hours outside the band.

## Reproduce the results

From the repository root, use the project’s CityLearn environment with Joshua’s MPC dependencies installed. Each command writes the selected controller’s hourly trajectory and summary to `participants/Mehdi/results/`. [MPC dependencies](../Joshua/requirements.txt)

```bash
python participants/Mehdi/hybrid_mpc.py --climate VT
python participants/Mehdi/hybrid_mpc.py --climate TX
```

Use `--period train` to replay a selected policy on its development month. To reproduce the earlier 12-hour MPC, run `python participants/Mehdi/run.py --climate VT` or substitute `TX`. The experiment log records the alternatives tested, their scores and why each finalist was selected. [Experiment history](docs/experiment-history.md)
