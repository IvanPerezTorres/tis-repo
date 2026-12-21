"""Draw Figures 1–7 and S1–S7 into results/figures/.

    python figures/make_all.py
"""
import fig1_stimulus_thresholds
import fig2_tis_vs_hfs
import fig3_beat_cycles
import fig4_plv_by_type
import fig5_phase_distributions
import figS1_S6_phase_polar
import figS7_rate_vm_by_type
import fig6_onset
import fig7_fixed_fields

if __name__ == "__main__":
    for module in (fig1_stimulus_thresholds, fig2_tis_vs_hfs, fig3_beat_cycles, fig4_plv_by_type,
                   fig5_phase_distributions, fig6_onset, fig7_fixed_fields,
                   figS1_S6_phase_polar, figS7_rate_vm_by_type):
        module.main()
