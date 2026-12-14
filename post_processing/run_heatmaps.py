"""
run_heatmaps.py

Edit the settings below, then run this file:
    python run_heatmaps.py
or press Run in your IDE. No command-line arguments needed.

Base parameter values live ONLY in the model's DEFAULTS dictionary
(zld_steady.py). Here you only list what is different for each sweep.

Sweepable parameters (use for x_param / y_param, or as override keys):
    Absolute:    li_price, water_price, elec_price, salt_price,
                 ro_elec_req, med_elec_req, ed_elec_req, cry_elec_req,
                 med_heat_req, cry_heat_req,
                 capex_ro, capex_med, capex_ed, capex_cry
    Multipliers (scaled from the model's DEFAULTS):
                 li_price_mult, water_price_mult,
                 ro_elec_req_mult, med_elec_req_mult, ed_elec_req_mult,
                 capex_ro_mult, capex_med_mult, capex_ed_mult, capex_cry_mult
"""

import pathlib

from dynamic_heatmaps import SweepConfig, run

# Define important paths
HERE = pathlib.Path(__file__).resolve().parent
OUTPUT_PATH = "results/plots/heatmaps"
MODEL_PATH = "src/neup_zld/core/zld_steady.py"


# -----------------------------------------------------------------------------
# Optional named parameter sets, passed as overrides.
# -----------------------------------------------------------------------------

# Values zld_steady.py had hardcoded before DEFAULTS was switched to the
# document's values.
PREVIOUS_FILE_VALUES = dict(
    ro_elec_req=4.5, ed_elec_req=3.5, cry_elec_req=3.5,
    med_heat_req=25.0, cry_heat_req=90.0, salt_price=0.0,
    capex_ro=500.0, capex_med=900.0, capex_ed=200.0, capex_cry=950.0,
)


# -----------------------------------------------------------------------------
# Sweeps to run. Each one gets its own output folder.
# -----------------------------------------------------------------------------

WATER   = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
LI      = [50, 75, 100, 150, 300, 500, 1000, 2000]
ED_ELEC = [1., 1.5, 2., 2.5, 3., 3.5, 4., 4.5, 5., 7.5, 10.]


def sweep(name, x_param, x_values, y_param, y_values, overrides=None, **options):
    return SweepConfig(
        model_path=MODEL_PATH,
        outdir=OUTPUT_PATH + "/" + name,
        x_param=x_param, x_values=x_values,
        y_param=y_param, y_values=y_values,
        overrides=overrides or {},
        **options,
    )


SWEEPS = [
    sweep("water_vs_li", "water_price", WATER, "li_price", LI), # Version 1
    # sweep("water_vs_li_2", "water_price", WATER, "li_price", LI, overrides=PREVIOUS_FILE_VALUES), # Version 2
    # sweep("EDelec_vs_li", "ed_elec_req", ED_ELEC, "li_price", LI),

    # Examples:
    # sweep("water_vs_li_previous_values", "water_price", WATER, "li_price", LI,
    #       overrides=PREVIOUS_FILE_VALUES),
    # sweep("water_vs_li_cheap_med", "water_price", WATER, "li_price", LI,
    #       overrides={"capex_med": 900.0}),
    # sweep("elec_vs_capex_cry_mult", "elec_price", [0.05, 0.10, 0.15, 0.20],
    #       "capex_cry_mult", [0.5, 1.0, 1.5, 2.0], show_times_symbol=True),
]

# Plot / run options you can add to any sweep(...) call:
#   font_size=14, show_title=False, show_times_symbol=False,
#   verbose_model_output=False (True = show solver output),
#   debug=False (True = print full tracebacks on errors)


if __name__ == "__main__":
    results = {}
    for cfg in SWEEPS:
        results[cfg.outdir] = run(cfg)