"""
run_heatmaps.py

Edit the settings below, then run this file:
    python run_heatmaps.py
or press Run in your IDE (VS Code, Spyder, PyCharm...). No command-line
arguments needed.

Keep this file in the same folder as
heatmap_absolute_value_matched_scheme_heat_capacity.py.

Sweepable parameters (use for x_param / y_param):
    Absolute:    li_price, water_price, elec_price, salt_price,
                 ro_elec_req, med_elec_req, ed_elec_req,
                 capex_ro, capex_med, capex_ed, capex_cry
    Multipliers: li_price_mult, water_price_mult,
                 ro_elec_req_mult, med_elec_req_mult, ed_elec_req_mult,
                 capex_ro_mult, capex_med_mult, capex_ed_mult, capex_cry_mult
"""

import pathlib

from dynamic_heatmaps import SweepConfig, run

# Relevant filepaths
HERE = pathlib.Path(__file__).resolve().parent
MODEL_PATH = "src/neup_zld/core/zld_steady.py"


# -----------------------------------------------------------------------------
# Sweeps to run. Add as many SweepConfig entries as you like; each one gets
# its own output folder.
# -----------------------------------------------------------------------------
SWEEPS = [
    SweepConfig(
        model_path=MODEL_PATH,
        outdir=HERE / "outputs" / "li_price_vs_water_price",

        x_param="water_price",
        x_values=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0],

        y_param="li_price",
        y_values=[50, 75, 100, 150, 300, 500, 1000, 2000],



        # Optional: fixed values for parameters that are NOT on an axis.
        # Anything you leave out uses the nominal default.
        # elec_price=0.10,
        # salt_price=0.01,
        # capex_cry=3000,

        # Optional: plot / run settings.
        font_size=14,
        show_title=False,
        verbose_model_output=False,  # True = show solver output
        debug=False,                 # True = print full tracebacks on errors
    ),

    # Example of a second sweep (uncomment to use):
    # SweepConfig(
    #     model_path=MODEL_PATH,
    #     outdir=HERE / "outputs" / "elec_price_vs_capex_cry_mult",
    #     x_param="elec_price",
    #     x_values=[0.05, 0.10, 0.15, 0.20],
    #     y_param="capex_cry_mult",
    #     y_values=[0.5, 1.0, 1.5, 2.0],
    # ),
]


if __name__ == "__main__":
    results = {}
    for cfg in SWEEPS:
        results[cfg.outdir] = run(cfg)