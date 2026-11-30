# Mehdi · Portfolio MPC

The goal is to make 25 homes follow an hourly district electricity target while keeping residents comfortable. Vermont is a winter heating case with a 20–24 °C comfort band. Texas is a summer cooling case with a 22–26 °C band. Each hour the controller plans ahead, applies its first action and updates the plan when new measurements arrive.

## How the controller evolved

1. **Start with the thermostat and batteries.** I ran the shared thermostat with idle batteries to measure how each home used electricity and how its indoor temperature changed. My first model predictive controller (MPC) used batteries to shift grid demand while the thermostat controlled comfort. In the January simulation, heating alone used more electricity than the district target allowed over the month. Moving battery energy between hours could address timing, but closing that energy gap also required changing heating decisions.
2. **Plan heat pumps and batteries together.** My first joint controller simulated 18 candidate plans over 12 hours. Each home had its own temperature model and starting pump command, but each plan tried a shared adjustment across the homes. Checking individual homes revealed where that approach struggled. A district could track its target while particular homes stayed too cold or too warm.
3. **Use feedback where the forecasts missed.** I tested more detailed temperature models, but they did not consistently improve forecasts across the validation weeks. In Vermont, adjusting heating from each home's measured temperature and recent trend reduced cold hours. In Texas, I combined that feedback with battery scheduling by dynamic programming, then added early cooling for homes warming toward the afternoon limit. This reduced July median discomfort from 70.47 to 32.19 K·h.
4. **Use Joshua’s optimizer to choose the actions.** Each hour, his quadratic program uses forecasts to choose heating or cooling power and battery charge or discharge for each home. I kept that optimizer and changed the forecasts it receives. The training runs selected a different approach for each climate. [Joshua’s optimizer](../Joshua/mpc_controller.py)

### What the final controllers do

- **Vermont learns from each home’s forecast errors.** Suppose a home was predicted to reach 21 °C at 7 a.m. and the thermometer reads 20 °C. The controller records the one-degree miss. If that home repeatedly comes up cold at 7 a.m., the next plan anticipates a colder morning there. It also tracks how the error varies with pump power, whether the home has recently been outside the comfort band, and whether its other electricity use was higher or lower than expected. The optimizer uses these corrected forecasts to plan heating and battery use over 14 hours. It can schedule more heat for that home before the expected cold period.
- **Texas estimates household demand from comparable days.** To plan for Saturday at 6 p.m., the controller looks at plug loads and hot-water demand at 6 p.m. over the previous four weeks. Recent weekends carry the most weight. The training-month hourly profile supplies an estimate when little recent history is available. If a home usually uses more electricity on weekend evenings, that expected demand enters the 24-hour plan. The optimizer can then schedule cooling earlier or save battery energy for the evening.

## Test-month results

I tested ten configurations per climate on January (Vermont) and June (Texas). I selected the lowest tracking error among configurations with training median discomfort at or below 15 K·h in Vermont and 5 K·h in Texas. The selected configurations were Vermont’s hourly forecast correction and Texas’s weekday/weekend demand forecast. February and July were scored in full, including simulator warm-up. These months had already been examined during earlier development.

| Climate and test month | Controller | NMBE (%) | CV-RMSE (%) | Median discomfort (K·h) | Exceedance (%) |
|---|---|---:|---:|---:|---:|
| Vermont · February | My earlier 12-hour MPC | +40.03 | 56.60 | 83.53 | 16.40 |
| | My final controller | +31.83 | 43.00 | 20.81 | 7.64 |
| Texas · July | My earlier 12-hour MPC | −3.10 | 30.94 | 32.19 | 14.05 |
| | My final controller | +3.27 | 15.99 | 1.96 | 0.88 |

**NMBE** measures signed energy bias. Positive values mean excess import. **CV-RMSE** measures hourly tracking error as a percentage of mean target demand. **Median discomfort** is the middle home’s accumulated degree-hours outside the band. **Exceedance** is the percentage of all building-hours outside the band.

## Reproduce the results

From the repository root, use the project’s CityLearn environment with Joshua’s MPC dependencies installed. Each command writes the selected controller’s hourly trajectory and summary to `participants/Mehdi/results/`. [MPC dependencies](../Joshua/requirements.txt)

```bash
python participants/Mehdi/hybrid_mpc.py --climate VT
python participants/Mehdi/hybrid_mpc.py --climate TX
```

Use `--period train` to replay a selected policy on its development month. To reproduce the earlier 12-hour MPC, run `python participants/Mehdi/run.py --climate VT` or substitute `TX`. The experiment log records the alternatives tested, their scores and why each finalist was selected. [Experiment history](docs/experiment-history.md)
